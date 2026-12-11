//! Serving a batch of sequences on the GPU (L8): NovaComp's `examples/kernels/llama_batch.nova`, where each kernel
//! takes B sequences, each with its own position, token and block table into one shared paged KV pool.
//!
//! [`GpuBatch`] holds the weights, the pool, and up to `max_batch` slots. A step decodes one token for each of the
//! first B slots: the host writes each slot's token (a prompt's, or the one it generated last), the kernels run (one
//! CUDA graph per batch size, captured the first time that size steps), and the B chosen tokens come back, four bytes
//! each. A projection is a matrix product, a 16 x 16 tile of rows by sequences a program, reading each weight once a
//! step for every 16 sequences, so a step's cost grows far more slowly than B. [`serve`] runs requests through it: a
//! request is admitted when a slot is free and its worst case (its prompt and all it may generate) fits in the free
//! blocks, as the L4 scheduler's Reserve policy admits; prompts are fed one token a step, so a request can join while
//! others are generating (continuous batching); a finished request gives its slot and its blocks back.

#![cfg(target_os = "linux")]

use crate::Error;
use crate::gpu::{Arg, Buffer, Gpu, Graph, cdiv, split_plan, upload_weights};
use crate::model::{Config, Model};
use std::collections::HashMap;
use std::path::Path;

/// The kernels a batched step launches, as compiled from NovaComp's examples/kernels/llama_batch.nova
pub const BATCH_KERNELS: [&str; 14] = [
    "embed_b",
    "rmsnorm_b",
    "matvec_b",
    "matvec_add_b",
    "swiglu_matvec_add_b",
    "matvec_part_b",
    "swiglu_part_b",
    "reduce_parts_b",
    "rope_store_b",
    "attend_split_b",
    "attend_combine_b",
    "argmax_blocks_b",
    "argmax_final_b",
    "advance_b",
];

/// Positions in a block of the paged pool (llama_batch.nova's kernels assume 16)
pub const BLOCK_TOKENS: usize = 16;

/// A batched projection's parts along its columns (split-K): a projection's 16 x 16 tiles of rows by sequences are
/// too few for the GPU when it has few rows (36 tiles for a 576-row projection, on 108 multiprocessors), so its
/// columns are split until there are about two programs a multiprocessor, each part a multiple of the kernels' 64
/// columns. Returns (columns a part, parts); one part is the projection's own kernel, more are matvec_part_b or
/// swiglu_part_b then reduce_parts_b. NovaComp's llama_check.py chooses the same.
pub fn split_k(rows: usize, cols: usize, batch_blocks: usize) -> (usize, usize) {
    let (tiles, chunks) = (rows.div_ceil(16) * batch_blocks, cols.div_ceil(64));
    let s = 216usize.div_ceil(tiles).clamp(1, chunks.max(1));
    let chunk = 64 * chunks.div_ceil(s);
    (chunk, cols.div_ceil(chunk))
}

/// What a projection does with its product
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Set,    // y = W x
    Add,    // y += W x: into the residual
    SwiGlu, // y += W (silu(gate) * up): x holds gate and up
}

/// A slot's sequence, as the device needs it: its blocks in order, and its position (the tokens already in its cache)
#[derive(Clone, Debug)]
pub struct Slot {
    pub blocks: Vec<i32>,
    pub pos: usize,
}

/// A model on the GPU for batches of sequences
pub struct GpuBatch {
    pub gpu: Gpu,
    config: Config,
    weights: HashMap<String, Buffer>,
    keys: Buffer,
    values: Buffer,
    tables: Buffer, // [max_batch, max_blocks] block ids
    pos: Buffer,    // [max_batch] positions, as floats: rope_store_b and attend_split_b read them, advance_b moves them
    tokens: Buffer, // [max_batch] tokens, as floats: the host writes them, argmax_final_b overwrites them
    cos: Buffer,
    sin: Buffer,
    scratch: HashMap<&'static str, Buffer>,
    graphs: HashMap<usize, Graph>,
    pub capacity: usize,   // positions a sequence may reach
    pub max_batch: usize,  // slots
    pub max_blocks: usize, // blocks a sequence may hold
    pub blocks: usize,     // blocks in the pool
    pub admit: usize,      // the most sequences serve runs at once (at most max_batch)
    pub use_graphs: bool,
}

// The parts buffer: the most floats any projection's split-K parts take, for a batch of up to b
fn parts_size(c: &Config, b: usize) -> usize {
    let qkv = (c.heads + 2 * c.kv_heads) * c.head_dim;
    let shapes = [
        (qkv, c.hidden),
        (c.hidden, c.heads * c.head_dim),
        (2 * c.intermediate, c.hidden),
        (c.hidden, c.intermediate),
        (c.vocab, c.hidden),
    ];
    let mut most = 1;
    for bb in 1..=b.div_ceil(16) {
        for (rows, cols) in shapes {
            let (_, parts) = split_k(rows, cols, bb);
            if parts > 1 {
                most = most.max(parts * (bb * 16).min(b) * rows);
            }
        }
    }
    most
}

impl GpuBatch {
    /// The model's weights (f32) on the GPU, a pool of `blocks` blocks, and `max_batch` slots of up to `capacity`
    /// positions each
    pub fn new(
        model: &Model,
        kernels: &Path,
        max_batch: usize,
        capacity: usize,
        blocks: usize,
    ) -> Result<GpuBatch, Error> {
        let gpu = Gpu::open(kernels, &BATCH_KERNELS)?;
        let c = model.config.clone();
        let weights = upload_weights(&gpu, model, false)?;
        let kv_dim = c.kv_heads * c.head_dim;
        let pool = blocks * c.layers * BLOCK_TOKENS * kv_dim * 4;
        let max_blocks = capacity.div_ceil(BLOCK_TOKENS);
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for p in 0..capacity {
            let (c2, s2) = crate::model::rope_angles(p, c.head_dim, c.rope_theta);
            cos.extend(c2);
            sin.extend(s2);
        }
        let (h, d, b) = (c.heads, c.head_dim, max_batch);
        let mut scratch = HashMap::new();
        for (name, n) in [
            ("x", b * c.hidden),
            ("xn", b * c.hidden),
            ("qkv", b * (h + 2 * c.kv_heads) * d),
            ("att", b * h * d),
            ("pm", b * h * 16),
            ("pl", b * h * 16),
            ("pacc", b * h * 16 * d),
            ("gu", b * 2 * c.intermediate),
            ("logits", b * c.vocab),
            ("parts", parts_size(&c, b)),
            ("best", b * c.vocab.div_ceil(1024)),
            ("at", b * c.vocab.div_ceil(1024)),
        ] {
            scratch.insert(name, gpu.alloc(n * 4)?);
        }
        Ok(GpuBatch {
            keys: gpu.alloc(pool)?,
            values: gpu.alloc(pool)?,
            tables: gpu.alloc(max_batch * max_blocks * 4)?,
            pos: gpu.alloc(max_batch * 4)?,
            tokens: gpu.alloc(max_batch * 4)?,
            cos: gpu.upload(&cos)?,
            sin: gpu.upload(&sin)?,
            gpu,
            config: c,
            weights,
            scratch,
            graphs: HashMap::new(),
            capacity,
            max_batch,
            max_blocks,
            blocks,
            admit: max_batch,
            use_graphs: true,
        })
    }

    fn w(&self, name: &str) -> Result<Arg, Error> {
        self.weights
            .get(name)
            .map(|b| Arg::Ptr(b.ptr))
            .ok_or_else(|| Error::Format(format!("no tensor '{name}' on the GPU")))
    }

    fn s(&self, name: &str) -> Arg {
        Arg::Ptr(self.scratch[name].ptr)
    }

    /// The slots' block tables and positions, written to the device: after sequences join or leave, as the slots'
    /// order is the kernels' batch axis
    pub fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error> {
        if slots.len() > self.max_batch {
            return Err(Error::CacheFull(format!("{} slots of {}", slots.len(), self.max_batch)));
        }
        let mut tables = vec![0i32; self.max_batch * self.max_blocks];
        let mut pos = vec![0f32; self.max_batch];
        for (i, s) in slots.iter().enumerate() {
            if s.blocks.len() > self.max_blocks {
                return Err(Error::CacheFull(format!("a sequence of {} blocks", s.blocks.len())));
            }
            tables[i * self.max_blocks..i * self.max_blocks + s.blocks.len()].copy_from_slice(&s.blocks);
            pos[i] = s.pos as f32;
        }
        self.gpu.wait()?;
        self.gpu.write(&self.tables, &tables)?;
        self.gpu.write(&self.pos, &pos)
    }

    /// One step for the first `tokens.len()` slots: each slot's token fed, its next token chosen and returned. The
    /// caller keeps each slot's position below `capacity` and its blocks enough for it.
    pub fn step(&mut self, tokens: &[u32]) -> Result<Vec<u32>, Error> {
        let b = tokens.len();
        if b == 0 || b > self.max_batch {
            return Err(Error::Format(format!(
                "a step of {b} sequences (1 to {})",
                self.max_batch
            )));
        }
        let t: Vec<f32> = tokens.iter().map(|&t| t as f32).collect();
        self.gpu.wait()?;
        self.gpu.write(&self.tokens, &t)?;
        if self.use_graphs {
            if !self.graphs.contains_key(&b) {
                self.gpu.begin_capture()?;
                let launched = self.launch_step(b);
                let graph = self.gpu.end_capture();
                launched?;
                self.graphs.insert(b, graph?);
            }
            let g = self.graphs.remove(&b).unwrap();
            let r = self.gpu.replay(&g);
            self.graphs.insert(b, g);
            r?;
        } else {
            self.launch_step(b)?;
        }
        let mut out = vec![0f32; b];
        self.gpu.wait()?;
        self.gpu.read(&self.tokens, &mut out)?;
        Ok(out.iter().map(|&t| t as u32).collect())
    }

    /// The last step's logits for slot `i`
    pub fn logits(&self, i: usize) -> Result<Vec<f32>, Error> {
        let v = self.config.vocab;
        let mut all = vec![0f32; (i + 1) * v];
        self.gpu.wait()?;
        self.gpu.read(&self.scratch["logits"], &mut all)?;
        Ok(all[i * v..].to_vec())
    }

    // A projection for the first b slots: its own kernel, or split-K parts and their sum
    #[allow(clippy::too_many_arguments)]
    fn project(&mut self, kind: Kind, w: Arg, x: Arg, y: Arg, rows: usize, cols: usize, b: usize) -> Result<(), Error> {
        let i = |n: usize| Arg::I32(n as i32);
        let bb = b.div_ceil(16);
        let (chunk, parts) = split_k(rows, cols, bb);
        if parts == 1 {
            let name = match kind {
                Kind::Set => "matvec_b",
                Kind::Add => "matvec_add_b",
                Kind::SwiGlu => "swiglu_matvec_add_b",
            };
            let args = [w, x, y, i(rows), i(cols), i(b)];
            return self.gpu.launch(name, (cdiv(rows, 16), bb as u32, 1), &args);
        }
        let name = if kind == Kind::SwiGlu {
            "swiglu_part_b"
        } else {
            "matvec_part_b"
        };
        let args = [w, x, self.s("parts"), i(rows), i(cols), i(b), i(chunk)];
        self.gpu
            .launch(name, (cdiv(rows, 16), bb as u32, parts as u32), &args)?;
        let args = [
            self.s("parts"),
            y,
            i(rows),
            i(b),
            i(parts),
            i(usize::from(kind != Kind::Set)),
        ];
        self.gpu
            .launch("reduce_parts_b", (cdiv(rows, 1024), b as u32, 1), &args)
    }

    // A step's launches for the first b slots, in llama_batch.nova's order
    fn launch_step(&mut self, b: usize) -> Result<(), Error> {
        let c = self.config.clone();
        let (hd, kv) = (c.head_dim, c.kv_heads);
        let qkv = (c.heads + 2 * kv) * hd;
        let eps = Arg::F32(c.eps);
        let i = |n: usize| Arg::I32(n as i32);
        let (bu, nb) = (b as u32, c.vocab.div_ceil(1024));
        let (tokens, pos, tables) = (
            Arg::Ptr(self.tokens.ptr),
            Arg::Ptr(self.pos.ptr),
            Arg::Ptr(self.tables.ptr),
        );
        let (cos, sin) = (Arg::Ptr(self.cos.ptr), Arg::Ptr(self.sin.ptr));
        let pool = (Arg::Ptr(self.keys.ptr), Arg::Ptr(self.values.ptr));
        let (chunk, parts) = split_plan(self.capacity);
        let args = [self.w("model.embed_tokens.weight")?, tokens, self.s("x"), i(c.hidden)];
        self.gpu.launch("embed_b", (cdiv(c.hidden, 64), bu, 1), &args)?;
        for l in 0..c.layers {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            let args = [
                self.s("x"),
                self.w(&p("input_layernorm.weight"))?,
                self.s("xn"),
                i(c.hidden),
                eps,
            ];
            self.gpu.launch("rmsnorm_b", (bu, 1, 1), &args)?;
            let (w, xn, q) = (self.w(&p("qkv"))?, self.s("xn"), self.s("qkv"));
            self.project(Kind::Set, w, xn, q, qkv, c.hidden, b)?;
            let args = [
                self.s("qkv"),
                cos,
                sin,
                pos,
                pool.0,
                pool.1,
                tables,
                i(c.heads),
                i(kv),
                i(hd),
                i(l),
                i(c.layers),
                i(self.max_blocks),
                i(qkv),
            ];
            self.gpu.launch("rope_store_b", ((c.heads + kv) as u32, bu, 1), &args)?;
            let args = [
                self.s("qkv"),
                pool.0,
                pool.1,
                tables,
                pos,
                self.s("pm"),
                self.s("pl"),
                self.s("pacc"),
                i(chunk),
                i(l),
                i(c.layers),
                i(c.heads),
                i(kv),
                i(hd),
                i(self.max_blocks),
                i(qkv),
                Arg::F32(1.0 / (hd as f32).sqrt()),
            ];
            self.gpu
                .launch("attend_split_b", (parts as u32, c.heads as u32, bu), &args)?;
            let args = [
                self.s("pm"),
                self.s("pl"),
                self.s("pacc"),
                self.s("att"),
                i(parts),
                i(c.heads),
                i(hd),
            ];
            self.gpu.launch("attend_combine_b", (c.heads as u32, bu, 1), &args)?;
            let (w, att, x) = (self.w(&p("self_attn.o_proj.weight"))?, self.s("att"), self.s("x"));
            self.project(Kind::Add, w, att, x, c.hidden, c.heads * hd, b)?;
            let args = [
                self.s("x"),
                self.w(&p("post_attention_layernorm.weight"))?,
                self.s("xn"),
                i(c.hidden),
                eps,
            ];
            self.gpu.launch("rmsnorm_b", (bu, 1, 1), &args)?;
            let gu_rows = 2 * c.intermediate;
            let (w, xn, gu) = (self.w(&p("gate_up"))?, self.s("xn"), self.s("gu"));
            self.project(Kind::Set, w, xn, gu, gu_rows, c.hidden, b)?;
            let (w, x) = (self.w(&p("mlp.down_proj.weight"))?, self.s("x"));
            self.project(Kind::SwiGlu, w, gu, x, c.hidden, c.intermediate, b)?;
        }
        let head = if c.tied {
            "model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let args = [
            self.s("x"),
            self.w("model.norm.weight")?,
            self.s("xn"),
            i(c.hidden),
            eps,
        ];
        self.gpu.launch("rmsnorm_b", (bu, 1, 1), &args)?;
        let (w, xn, logits) = (self.w(head)?, self.s("xn"), self.s("logits"));
        self.project(Kind::Set, w, xn, logits, c.vocab, c.hidden, b)?;
        let args = [self.s("logits"), self.s("best"), self.s("at"), i(c.vocab), i(nb)];
        self.gpu.launch("argmax_blocks_b", (nb as u32, bu, 1), &args)?;
        let args = [self.s("best"), self.s("at"), tokens, i(nb)];
        self.gpu.launch("argmax_final_b", (bu, 1, 1), &args)?;
        self.gpu.launch("advance_b", (cdiv(b, 64), 1, 1), &[pos, i(b)])?;
        Ok(())
    }
}

impl Drop for GpuBatch {
    fn drop(&mut self) {
        let none = || Buffer { ptr: 0, bytes: 0 };
        let mut all: Vec<Buffer> = self.weights.drain().map(|(_, b)| b).collect();
        all.extend(self.scratch.drain().map(|(_, b)| b));
        for b in [
            &mut self.keys,
            &mut self.values,
            &mut self.tables,
            &mut self.pos,
            &mut self.tokens,
            &mut self.cos,
            &mut self.sin,
        ] {
            all.push(std::mem::replace(b, none()));
        }
        for b in all {
            self.gpu.free(b);
        }
    }
}

/// A request to serve: its prompt, and the tokens to generate
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
}

/// What a run did
#[derive(Clone, Debug, Default)]
pub struct Served {
    pub outputs: Vec<Vec<u32>>, // each request's generated tokens, in submission order
    pub steps: usize,
    pub tokens: usize,    // tokens fed (prompts and generated), summed over steps
    pub batch_sum: usize, // sequences in each step, summed: over steps, the mean batch
    pub peak_batch: usize,
    pub seconds: f64,
}

struct Active {
    request: usize,
    blocks: Vec<i32>,
    fed: usize,        // tokens in its cache
    next: Option<u32>, // the token it chose last step, to feed next
}

/// What `serve` drives: the GPU, or in tests a stand-in on the CPU
pub trait Batcher {
    /// (positions a sequence may reach, blocks in the pool, sequences a step may take)
    fn limits(&self) -> (usize, usize, usize);
    /// The slots' blocks and positions, after sequences join or leave (their order is the batch's)
    fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error>;
    /// One step for the first tokens.len() slots: each slot's token fed, its next token returned
    fn step(&mut self, tokens: &[u32]) -> Result<Vec<u32>, Error>;
    /// Everything launched, finished
    fn finish(&mut self) -> Result<(), Error>;
}

impl Batcher for GpuBatch {
    fn limits(&self) -> (usize, usize, usize) {
        (self.capacity, self.blocks, self.admit.min(self.max_batch))
    }
    fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error> {
        GpuBatch::set_slots(self, slots)
    }
    fn step(&mut self, tokens: &[u32]) -> Result<Vec<u32>, Error> {
        GpuBatch::step(self, tokens)
    }
    fn finish(&mut self) -> Result<(), Error> {
        self.gpu.wait()
    }
}

/// Called after each step for each running sequence: (the batcher, its request, its position, its slot)
pub type StepCheck<'a, B> = dyn FnMut(&B, usize, usize, usize) -> Result<(), Error> + 'a;

/// Every request served to the end, its slots and blocks reused as requests finish. A request is admitted in
/// submission order when a slot is free and its worst case fits in the free blocks (so nothing is ever preempted);
/// each step feeds every running sequence one token. `check`, if given, is called after each step with (request,
/// its position, the slot's index) to compare logits.
pub fn serve<B: Batcher>(
    gpu: &mut B,
    requests: &[Request],
    mut check: Option<&mut StepCheck<B>>,
) -> Result<Served, Error> {
    let (capacity, blocks, most) = gpu.limits();
    let mut free: Vec<i32> = (0..blocks as i32).rev().collect();
    let mut waiting: std::collections::VecDeque<usize> = (0..requests.len()).collect();
    let mut active: Vec<Active> = Vec::new();
    let mut served = Served {
        outputs: vec![Vec::new(); requests.len()],
        ..Default::default()
    };
    for r in requests {
        let need = r.prompt.len() + r.max_tokens;
        if r.prompt.is_empty() || need > capacity || need.div_ceil(BLOCK_TOKENS) > blocks {
            return Err(Error::CacheFull(format!(
                "a request of {} prompt tokens and {} more: the GPU holds {capacity} positions a sequence, {blocks} \
                 blocks",
                r.prompt.len(),
                r.max_tokens
            )));
        }
    }
    let t0 = std::time::Instant::now();
    let mut changed = true;
    while !waiting.is_empty() || !active.is_empty() {
        while let Some(&r) = waiting.front() {
            let need = (requests[r].prompt.len() + requests[r].max_tokens).div_ceil(BLOCK_TOKENS);
            if active.len() >= most || need > free.len() {
                break;
            }
            waiting.pop_front();
            let blocks = (0..need).map(|_| free.pop().unwrap()).collect();
            active.push(Active {
                request: r,
                blocks,
                fed: 0,
                next: None,
            });
            changed = true;
        }
        if changed {
            let slots: Vec<Slot> = active
                .iter()
                .map(|a| Slot {
                    blocks: a.blocks.clone(),
                    pos: a.fed,
                })
                .collect();
            gpu.set_slots(&slots)?;
            changed = false;
        }
        let tokens: Vec<u32> = active
            .iter()
            .map(|a| a.next.unwrap_or_else(|| requests[a.request].prompt[a.fed]))
            .collect();
        let chosen = gpu.step(&tokens)?;
        served.steps += 1;
        served.tokens += active.len();
        served.batch_sum += active.len();
        served.peak_batch = served.peak_batch.max(active.len());
        if let Some(check) = check.as_mut() {
            for (i, a) in active.iter().enumerate() {
                check(gpu, a.request, a.fed, i)?;
            }
        }
        // Every slot's token taken by the slot's index in this step, before any slot moves
        let mut finished = Vec::new();
        for (i, a) in active.iter_mut().enumerate() {
            a.fed += 1;
            let r = &requests[a.request];
            if a.fed >= r.prompt.len() {
                served.outputs[a.request].push(chosen[i]);
                a.next = Some(chosen[i]);
            }
            if served.outputs[a.request].len() == r.max_tokens {
                finished.push(i);
            }
        }
        // Then the finished ones leave, from the highest slot down: each swap_remove moves the last slot into the
        // freed one, and the last is never one still to be removed
        for &i in finished.iter().rev() {
            let done = active.swap_remove(i);
            free.extend(done.blocks);
            changed = true;
        }
    }
    gpu.finish()?;
    served.seconds = t0.elapsed().as_secs_f64();
    Ok(served)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A stand-in for the GPU: each slot's sequence lives in its blocks (keyed by its first block, as the GPU's cache
    // lives in the pool, not in the slot), and the next token is a hash of every token the sequence has been fed. A
    // slot that moved and took another's token, or a sequence fed at the wrong position, gives different tokens.
    struct Fake {
        limits: (usize, usize, usize),
        slots: Vec<Slot>,
        fed: std::collections::HashMap<i32, Vec<u32>>,
    }

    impl Fake {
        fn new(most: usize) -> Fake {
            Fake {
                limits: (128, 64, most),
                slots: Vec::new(),
                fed: Default::default(),
            }
        }
    }

    impl Batcher for Fake {
        fn limits(&self) -> (usize, usize, usize) {
            self.limits
        }
        fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error> {
            self.slots = slots.to_vec();
            for s in slots {
                // a sequence's history is its first pos tokens (a new one starts empty, as a reused block's old
                // keys and values are masked by the position)
                self.fed.entry(s.blocks[0]).or_default().truncate(s.pos);
            }
            Ok(())
        }
        fn step(&mut self, tokens: &[u32]) -> Result<Vec<u32>, Error> {
            let mut out = Vec::new();
            for (i, &t) in tokens.iter().enumerate() {
                let slot = &mut self.slots[i];
                let h = self.fed.entry(slot.blocks[0]).or_default();
                assert_eq!(h.len(), slot.pos, "a sequence fed at the wrong position");
                h.push(t);
                slot.pos += 1;
                let mut x: u64 = 1469598103934665603;
                for &v in h.iter() {
                    x = (x ^ v as u64).wrapping_mul(1099511628211);
                }
                out.push((x % 50_000) as u32);
            }
            Ok(out)
        }
        fn finish(&mut self) -> Result<(), Error> {
            Ok(())
        }
    }

    fn requests() -> Vec<Request> {
        (0..12)
            .map(|i| Request {
                prompt: (0..3 + (i * 5) % 9).map(|k| (i * 100 + k) as u32).collect(),
                max_tokens: 2 + (i * 7) % 11,
            })
            .collect()
    }

    #[test]
    fn a_batch_gives_each_request_its_tokens_alone() {
        let reqs = requests();
        let alone: Vec<Vec<u32>> = reqs
            .iter()
            .map(|r| {
                serve(&mut Fake::new(1), std::slice::from_ref(r), None)
                    .unwrap()
                    .outputs
                    .remove(0)
            })
            .collect();
        for most in [1, 2, 3, 5, 8, 12] {
            let served = serve(&mut Fake::new(most), &reqs, None).unwrap();
            assert_eq!(served.outputs, alone, "a batch of up to {most}");
            assert!(served.peak_batch <= most);
            let fed: usize = reqs.iter().map(|r| r.prompt.len() + r.max_tokens - 1).sum();
            assert_eq!(
                served.tokens, fed,
                "every request fed its prompt and all but its last token"
            );
        }
    }

    #[test]
    fn split_k_gives_small_projections_parts() {
        // SmolLM2-135M's projections at one block of 16 sequences: (rows, columns) -> (columns a part, parts)
        assert_eq!(split_k(576, 1536, 1), (256, 6)); // down: 36 tiles, 6 parts
        assert_eq!(split_k(576, 576, 1), (128, 5)); // output projection
        assert_eq!(split_k(960, 576, 1), (192, 3)); // q/k/v
        assert_eq!(split_k(3072, 576, 1), (320, 2)); // gate/up
        assert_eq!(split_k(49152, 576, 1), (576, 1)); // the output layer: enough tiles already
        assert_eq!(split_k(576, 1536, 2), (512, 3)); // a second block of sequences, half the parts
        assert_eq!(split_k(32, 32, 1), (64, 1)); // narrower than one part
    }

    #[test]
    fn requests_wait_for_blocks_and_reuse_them() {
        // 64 blocks of 16 positions; each request needs 5 (up to 80 positions), so at most 12 run at once
        let reqs: Vec<Request> = (0..30)
            .map(|i| Request {
                prompt: vec![i as u32; 70],
                max_tokens: 10,
            })
            .collect();
        let served = serve(&mut Fake::new(32), &reqs, None).unwrap();
        assert_eq!(served.peak_batch, 12);
        assert!(served.outputs.iter().all(|o| o.len() == 10));
    }
}
