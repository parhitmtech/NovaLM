//! Tensor parallelism on GPUs (NovaComp's docs/DISTRIBUTED.md, P4b): one sequence decoded by a Llama model split
//! over N GPUs of one node, as Megatron-LM splits a decoder, with llama.nova's kernels on each.
//!
//! - **Attention by heads.** Rank r takes query heads r·H/N to (r+1)·H/N − 1 and the KV heads they read: SmolLM2's 9
//!   query heads on 3 KV heads split over 3 GPUs as whole groups, so attention needs no communication, and each
//!   rank's KV cache holds only its heads. Its rows of q/k/v are a contiguous slice of each matrix (column-parallel).
//! - **The MLP by its intermediate size.** Rank r takes rows r·I/N to (r+1)·I/N − 1 of gate and of up, and SwiGLU's
//!   product of those is its share of the down projection's input.
//! - **The output and down projections by their input columns** (row-parallel): each rank's product is partial, and
//!   the ranks' sum is the whole. Twice a layer the ranks sum 2.3 KB (SmolLM2's 576 floats): small enough that one
//!   step beats a ring's 2(N − 1). Each GPU pulls every rank's partial over NVLink (a peer copy, after an event that
//!   says it is written) and adds them with the residual (llama_batch.nova's reduce_parts_b), in the same order on
//!   every GPU, so every rank's activations are the same to the bit.
//! - **The output layer by vocabulary.** Each rank computes 1/N of the logits from its rows of the output matrix (of
//!   the embedding table, for a tied model); each rank's argmax, with its value, goes to the host, which takes the
//!   largest (the lowest index of equals, as one GPU's argmax does) and gives the token to every rank.
//!
//! The embedding table and the norms are whole on every rank. Each all-reduce has a buffer of its own (two a layer),
//! so no GPU overwrites a partial another may still be reading within a step; a step ends with the host reading the
//! token, which every GPU has finished by then.
//!
//! Linux only, as gpu.rs.

#![cfg(target_os = "linux")]

use crate::Error;
use crate::gpu::{Arg, Buffer, Event, Gpu, HEAD_ROWS, ROWS, cdiv, split_plan};
use crate::model::{Config, Model};
use crate::tp::{check, read, rows, shard_layer};
use std::collections::HashMap;
use std::path::Path;

/// The kernels a rank launches: llama.nova's f32 decode kernels, and llama_batch.nova's sum of parts
pub const TP_KERNELS: [&str; 13] = [
    "embed",
    "norm_matvec",
    "rmsnorm",
    "matvec",
    "matvec_head",
    "swiglu_matvec_add",
    "rope_store",
    "attend_split",
    "attend_combine",
    "argmax_blocks",
    "argmax_final",
    "advance",
    "reduce_parts_b",
];

/// One GPU's share: its weights, its KV cache (its KV heads), and its buffers
struct Rank {
    gpu: Gpu,
    weights: HashMap<String, Buffer>,
    keys: Buffer,
    values: Buffer,
    table: Buffer,
    state: Buffer, // the position and the length after it, as floats (rope_store and attend_split read it)
    cos: Buffer,
    sin: Buffer,
    scratch: HashMap<&'static str, Buffer>,
    parts: Vec<Buffer>,  // this rank's partial of each all-reduce: two a layer, `hidden` floats each
    gather: Vec<Buffer>, // every rank's partials of each, side by side: N · hidden floats
    written: Event,      // recorded when this rank's partial is written
}

impl Rank {
    fn w(&self, name: &str) -> Arg {
        Arg::Ptr(self.weights[name].ptr)
    }
    fn s(&self, name: &str) -> Arg {
        Arg::Ptr(self.scratch[name].ptr)
    }
}

/// A model split over N GPUs, decoding one sequence
pub struct GpuTpModel {
    ranks: Vec<Rank>,
    config: Config,
    capacity: usize,
    pos: usize,
    token: Option<u32>, // the token the last step chose, which the next step without one is given
}

impl GpuTpModel {
    /// The model's weights split over GPUs 0 to `ranks` − 1 (each kernel from `kernels`), each with a cache of
    /// `capacity` positions of its KV heads
    pub fn new(model: &Model, kernels: &Path, capacity: usize, ranks: usize) -> Result<GpuTpModel, Error> {
        let c = model.config.clone();
        check(&c, ranks)?;
        let available = Gpu::count()?;
        if available < ranks {
            return Err(Error::Format(format!(
                "tensor parallelism over {ranks} GPUs, and this machine has {available}"
            )));
        }
        let (hd, h, kv, i, v) = (
            c.head_dim,
            c.heads / ranks,
            c.kv_heads / ranks,
            c.intermediate / ranks,
            c.vocab / ranks,
        );
        let embed = read(model, "model.embed_tokens.weight")?;
        let norm = read(model, "model.norm.weight")?;
        let head = if c.tied {
            None
        } else {
            Some(read(model, "lm_head.weight")?)
        };
        let max_blocks = capacity.div_ceil(16);
        let table: Vec<i32> = (0..max_blocks as i32).collect();
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for pos in 0..capacity {
            let (c2, s2) = crate::model::rope_angles(pos, hd, c.rope_theta);
            cos.extend(c2);
            sin.extend(s2);
        }
        let mut all = Vec::new();
        for r in 0..ranks {
            let gpu = Gpu::open_device(kernels, &TP_KERNELS, r)?;
            let mut weights = HashMap::new();
            weights.insert("embed".to_string(), gpu.upload(&embed)?);
            weights.insert("norm".to_string(), gpu.upload(&norm)?);
            if let Some(m) = &head {
                weights.insert("head".to_string(), gpu.upload(&rows(m, c.hidden, r * v, (r + 1) * v))?);
            }
            for l in 0..c.layers {
                for (name, values) in shard_layer(model, l, ranks, r)? {
                    weights.insert(format!("{l}.{name}"), gpu.upload(&values)?);
                }
            }
            let pool = max_blocks * c.layers * 16 * kv * hd * 4;
            let mut scratch = HashMap::new();
            for (name, n) in [
                ("x", c.hidden),
                ("xn", c.hidden),
                ("qkv", (h + 2 * kv) * hd),
                ("att", h * hd),
                ("pm", h * 16),
                ("pl", h * 16),
                ("pacc", h * 16 * hd),
                ("gu", 2 * i),
                ("logits", v),
                ("best", v.div_ceil(1024)),
                ("at", v.div_ceil(1024)),
                ("token", 1),
            ] {
                scratch.insert(name, gpu.alloc(n * 4)?);
            }
            let mut parts = Vec::new();
            let mut gather = Vec::new();
            for _ in 0..2 * c.layers {
                parts.push(gpu.alloc(c.hidden * 4)?);
                gather.push(gpu.alloc(ranks * c.hidden * 4)?);
            }
            all.push(Rank {
                keys: gpu.alloc(pool)?,
                values: gpu.alloc(pool)?,
                table: gpu.upload(&table)?,
                state: gpu.upload(&[0.0f32, 1.0])?,
                cos: gpu.upload(&cos)?,
                sin: gpu.upload(&sin)?,
                written: gpu.event()?,
                gpu,
                weights,
                scratch,
                parts,
                gather,
            });
        }
        for a in 0..ranks {
            for b in 0..ranks {
                if a != b {
                    all[a].gpu.reach(&all[b].gpu)?;
                }
            }
        }
        Ok(GpuTpModel {
            ranks: all,
            config: c,
            capacity,
            pos: 0,
            token: None,
        })
    }

    /// The bytes of weights one GPU holds
    pub fn weight_bytes(&self) -> usize {
        self.ranks[0].weights.values().map(|b| b.bytes).sum()
    }

    /// Back to an empty cache on every GPU
    pub fn reset(&mut self) -> Result<(), Error> {
        for r in &self.ranks {
            r.gpu.write(&r.state, &[0.0f32, 1.0])?;
        }
        self.pos = 0;
        self.token = None;
        Ok(())
    }

    /// One step: `token` given (a prompt's), or None for the token the last step chose
    pub fn step(&mut self, token: Option<u32>) -> Result<(), Error> {
        if self.pos == self.capacity {
            return Err(Error::CacheFull(format!(
                "the GPU caches hold {} positions",
                self.capacity
            )));
        }
        let t = token
            .or(self.token)
            .ok_or_else(|| Error::Format("a first step needs a token".into()))?;
        for r in &self.ranks {
            r.gpu.wait()?;
            r.gpu.write(&r.scratch["token"], &[t as f32])?;
        }
        self.launch_step()?;
        self.pos += 1;
        self.token = Some(self.choose()?);
        Ok(())
    }

    /// The next token: each rank's argmax of its logits, and its value; the largest, the lowest index of equals
    fn choose(&self) -> Result<u32, Error> {
        let v = self.config.vocab / self.ranks.len();
        let mut best: Option<(f32, u32)> = None;
        for (r, rank) in self.ranks.iter().enumerate() {
            let mut at = [0.0f32];
            rank.gpu.wait()?;
            rank.gpu.read(&rank.scratch["token"], &mut at)?;
            let mut value = [0.0f32];
            rank.gpu.read_at(&rank.scratch["logits"], at[0] as usize, &mut value)?;
            let index = (r * v) as u32 + at[0] as u32;
            if best.is_none_or(|(b, _)| value[0] > b) {
                best = Some((value[0], index));
            }
        }
        Ok(best.unwrap().1)
    }

    /// The token the last step chose
    pub fn next(&self) -> Option<u32> {
        self.token
    }

    /// The last step's logits, every rank's share in order
    pub fn logits(&self) -> Result<Vec<f32>, Error> {
        let v = self.config.vocab / self.ranks.len();
        let mut out = vec![0.0f32; self.config.vocab];
        for (r, rank) in self.ranks.iter().enumerate() {
            rank.gpu.wait()?;
            rank.gpu.read(&rank.scratch["logits"], &mut out[r * v..(r + 1) * v])?;
        }
        Ok(out)
    }

    /// The logits after `token`, its keys and values added to the caches
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        self.step(Some(token))?;
        self.logits()
    }

    /// The all-reduce of partial `k`: every GPU pulls every rank's partial (after its event) beside the others, then
    /// adds them in rank order, with its residual x
    fn all_reduce(&mut self, k: usize) -> Result<(), Error> {
        let n = self.ranks.len();
        let bytes = self.config.hidden * 4;
        for r in &self.ranks {
            r.gpu.record(&r.written)?;
        }
        for d in 0..n {
            for q in 0..n {
                let (to, from) = (&self.ranks[d], &self.ranks[q]);
                to.gpu.wait_for(&from.written)?;
                to.gpu
                    .copy_from(&to.gather[k], q * bytes, &from.gpu, &from.parts[k], bytes)?;
            }
            let rank = &mut self.ranks[d];
            let args = [
                Arg::Ptr(rank.gather[k].ptr),
                rank.s("x"),
                Arg::I32(self.config.hidden as i32),
                Arg::I32(1),
                Arg::I32(n as i32),
                Arg::I32(1),
            ];
            rank.gpu
                .launch("reduce_parts_b", (cdiv(self.config.hidden, 1024), 1, 1), &args)?;
        }
        Ok(())
    }

    fn launch_step(&mut self) -> Result<(), Error> {
        let c = self.config.clone();
        let n = self.ranks.len();
        let (hd, h, kv, i, v) = (c.head_dim, c.heads / n, c.kv_heads / n, c.intermediate / n, c.vocab / n);
        let int = |x: usize| Arg::I32(x as i32);
        let eps = Arg::F32(c.eps);
        let (chunk, parts) = split_plan(self.capacity);
        for rank in &mut self.ranks {
            let args = [rank.w("embed"), rank.s("token"), rank.s("x"), int(c.hidden)];
            rank.gpu.launch("embed", (cdiv(c.hidden, 64), 1, 1), &args)?;
        }
        for l in 0..c.layers {
            // Attention on each rank's heads; the output projection's partial
            for rank in &mut self.ranks {
                let q = rank.s("qkv");
                let (state, len) = (Arg::Ptr(rank.state.ptr), Arg::Ptr(rank.state.ptr + 4));
                let (keys, values, table) = (
                    Arg::Ptr(rank.keys.ptr),
                    Arg::Ptr(rank.values.ptr),
                    Arg::Ptr(rank.table.ptr),
                );
                let args = [
                    rank.s("x"),
                    rank.w(&format!("{l}.in_norm")),
                    rank.w(&format!("{l}.qkv")),
                    q,
                    int((h + 2 * kv) * hd),
                    int(c.hidden),
                    eps,
                ];
                rank.gpu
                    .launch("norm_matvec", (cdiv((h + 2 * kv) * hd, ROWS), 1, 1), &args)?;
                let args = [
                    q,
                    Arg::Ptr(rank.cos.ptr),
                    Arg::Ptr(rank.sin.ptr),
                    state,
                    keys,
                    values,
                    table,
                    int(h),
                    int(kv),
                    int(hd),
                    int(l),
                    int(c.layers),
                ];
                rank.gpu.launch("rope_store", ((h + kv) as u32, 1, 1), &args)?;
                let args = [
                    q,
                    keys,
                    values,
                    table,
                    len,
                    rank.s("pm"),
                    rank.s("pl"),
                    rank.s("pacc"),
                    int(chunk),
                    int(l),
                    int(c.layers),
                    int(h),
                    int(kv),
                    int(hd),
                    Arg::F32(1.0 / (hd as f32).sqrt()),
                ];
                rank.gpu.launch("attend_split", (parts as u32, h as u32, 1), &args)?;
                let args = [
                    rank.s("pm"),
                    rank.s("pl"),
                    rank.s("pacc"),
                    rank.s("att"),
                    int(parts),
                    int(hd),
                ];
                rank.gpu.launch("attend_combine", (h as u32, 1, 1), &args)?;
                let args = [
                    rank.w(&format!("{l}.o")),
                    rank.s("att"),
                    Arg::Ptr(rank.parts[2 * l].ptr),
                    int(c.hidden),
                    int(h * hd),
                ];
                rank.gpu.launch("matvec", (cdiv(c.hidden, ROWS), 1, 1), &args)?;
            }
            self.all_reduce(2 * l)?;
            // The MLP on each rank's share; the down projection's partial
            for rank in &mut self.ranks {
                let args = [
                    rank.s("x"),
                    rank.w(&format!("{l}.post_norm")),
                    rank.s("xn"),
                    int(c.hidden),
                    eps,
                ];
                rank.gpu.launch("rmsnorm", (1, 1, 1), &args)?;
                let args = [
                    rank.w(&format!("{l}.gate_up")),
                    rank.s("xn"),
                    rank.s("gu"),
                    int(2 * i),
                    int(c.hidden),
                ];
                rank.gpu.launch("matvec", (cdiv(2 * i, ROWS), 1, 1), &args)?;
                rank.gpu.zero(&rank.parts[2 * l + 1])?;
                let args = [
                    rank.w(&format!("{l}.down")),
                    rank.s("gu"),
                    Arg::Ptr(rank.parts[2 * l + 1].ptr),
                    int(c.hidden),
                    int(i),
                ];
                rank.gpu
                    .launch("swiglu_matvec_add", (cdiv(c.hidden, ROWS), 1, 1), &args)?;
            }
            self.all_reduce(2 * l + 1)?;
        }
        // The output layer: each rank's rows of it, its logits' argmax
        for (r, rank) in self.ranks.iter_mut().enumerate() {
            let args = [rank.s("x"), rank.w("norm"), rank.s("xn"), int(c.hidden), eps];
            rank.gpu.launch("rmsnorm", (1, 1, 1), &args)?;
            let head = match rank.weights.get("head") {
                Some(b) => Arg::Ptr(b.ptr),
                None => Arg::Ptr(rank.weights["embed"].ptr + (r * v * c.hidden * 4) as u64), // tied: its rows of the table
            };
            let args = [head, rank.s("xn"), rank.s("logits"), int(v), int(c.hidden)];
            rank.gpu.launch("matvec_head", (cdiv(v, HEAD_ROWS), 1, 1), &args)?;
            let blocks = v.div_ceil(1024);
            let args = [rank.s("logits"), rank.s("best"), rank.s("at"), int(v)];
            rank.gpu.launch("argmax_blocks", (blocks as u32, 1, 1), &args)?;
            let args = [rank.s("best"), rank.s("at"), rank.s("token"), int(blocks)];
            rank.gpu.launch("argmax_final", (1, 1, 1), &args)?;
            let state = Arg::Ptr(rank.state.ptr);
            rank.gpu.launch("advance", (1, 1, 1), &[state])?;
        }
        Ok(())
    }
}

impl Drop for GpuTpModel {
    fn drop(&mut self) {
        for rank in &mut self.ranks {
            let none = || Buffer { ptr: 0, bytes: 0 };
            let mut all: Vec<Buffer> = rank.weights.drain().map(|(_, b)| b).collect();
            all.extend(rank.scratch.drain().map(|(_, b)| b));
            all.append(&mut rank.parts);
            all.append(&mut rank.gather);
            for b in [
                &mut rank.keys,
                &mut rank.values,
                &mut rank.table,
                &mut rank.state,
                &mut rank.cos,
                &mut rank.sin,
            ] {
                all.push(std::mem::replace(b, none()));
            }
            for b in all {
                rank.gpu.free(b);
            }
        }
    }
}
