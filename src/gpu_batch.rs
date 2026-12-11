//! Serving a batch of sequences on the GPU (L8): NovaComp's `examples/kernels/llama_batch.nova`, where each kernel
//! takes R rows, a row one token of one sequence (its position, and its sequence's block table into one shared paged
//! KV pool).
//!
//! [`GpuBatch`] holds the weights, the pool, and up to `max_seqs` sequences' block tables. A step feeds a list of
//! rows: a decoding sequence one row (the token it generated last), a new request its prompt as many rows at once
//! (prefill), its tokens at consecutive positions. The rows' keys and values are all written before any row attends,
//! and each row attends up to its own position, so a prompt attends causally within itself. Only the rows that need a
//! next token (each sequence's last row in the step) are gathered for the output layer, and their tokens come back,
//! four bytes each. A step of decoding rows only is replayed as a CUDA graph, one per batch size, captured the first
//! time; a step with prompt rows is launched directly. A projection is a matrix product on tensor cores, a 16 x 16
//! tile of output rows by token rows a program, so it reads each weight once a step for every 16 rows.
//!
//! [`serve`] runs requests through it: a request is admitted when a slot is free and its worst case (its prompt and
//! all it may generate) fits in the free blocks, as the L4 scheduler's Reserve policy admits; its prompt goes in its
//! first steps, up to `prefill` tokens a step, while others generate (continuous batching); a finished request gives
//! its slot and its blocks back.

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
    "gather_rows_b",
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

/// A sequence's blocks in order, as the device's block table holds them
#[derive(Clone, Debug)]
pub struct Slot {
    pub blocks: Vec<i32>,
}

/// One token of one sequence in a step: the sequence's slot, the token's position, the token
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub slot: usize,
    pub pos: usize,
    pub token: u32,
}

/// A model on the GPU for batches of rows
pub struct GpuBatch {
    pub gpu: Gpu,
    config: Config,
    weights: HashMap<String, Buffer>,
    keys: Buffer,
    values: Buffer,
    tables: Buffer, // [max_seqs, max_blocks] block ids
    tokens: Buffer, // [max_rows] each row's token, as a float
    pos: Buffer,    // [max_rows] each row's position, as a float
    seqs: Buffer,   // [max_rows] each row's slot, an int
    idx: Buffer,    // [max_seqs] the rows gathered for the output layer, ints
    next: Buffer,   // [max_seqs] the gathered rows' next tokens, floats
    cos: Buffer,
    sin: Buffer,
    scratch: HashMap<&'static str, Buffer>,
    graphs: HashMap<usize, Graph>,
    pub capacity: usize,   // positions a sequence may reach
    pub max_seqs: usize,   // sequences (slots), and rows gathered for outputs
    pub max_rows: usize,   // rows a step
    pub max_blocks: usize, // blocks a sequence may hold
    pub blocks: usize,     // blocks in the pool
    pub admit: usize,      // the most sequences serve runs at once (at most max_seqs)
    pub prefill: usize,    // the most prompt tokens a sequence feeds a step (1: one a step, as decoding)
    pub use_graphs: bool,
}

// The parts buffer: the most floats any projection's split-K parts take, for up to r rows
fn parts_size(c: &Config, r: usize) -> usize {
    let qkv = (c.heads + 2 * c.kv_heads) * c.head_dim;
    let shapes = [
        (qkv, c.hidden),
        (c.hidden, c.heads * c.head_dim),
        (2 * c.intermediate, c.hidden),
        (c.hidden, c.intermediate),
        (c.vocab, c.hidden),
    ];
    let mut most = 1;
    for bb in 1..=r.div_ceil(16) {
        for (rows, cols) in shapes {
            let (_, parts) = split_k(rows, cols, bb);
            if parts > 1 {
                most = most.max(parts * (bb * 16).min(r) * rows);
            }
        }
    }
    most
}

impl GpuBatch {
    /// The model's weights (f32) on the GPU, a pool of `blocks` blocks, `max_seqs` sequences of up to `capacity`
    /// positions each, and steps of up to `max_rows` rows
    pub fn new(
        model: &Model,
        kernels: &Path,
        max_seqs: usize,
        max_rows: usize,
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
        let (h, d, r, o) = (c.heads, c.head_dim, max_rows, max_seqs);
        let mut scratch = HashMap::new();
        for (name, n) in [
            ("x", r * c.hidden),
            ("xn", r * c.hidden),
            ("qkv", r * (h + 2 * c.kv_heads) * d),
            ("att", r * h * d),
            ("pm", r * h * 16),
            ("pl", r * h * 16),
            ("pacc", r * h * 16 * d),
            ("gu", r * 2 * c.intermediate),
            ("parts", parts_size(&c, r)),
            ("gathered", o * c.hidden),
            ("logits", o * c.vocab),
            ("best", o * c.vocab.div_ceil(1024)),
            ("at", o * c.vocab.div_ceil(1024)),
        ] {
            scratch.insert(name, gpu.alloc(n * 4)?);
        }
        Ok(GpuBatch {
            keys: gpu.alloc(pool)?,
            values: gpu.alloc(pool)?,
            tables: gpu.alloc(max_seqs * max_blocks * 4)?,
            tokens: gpu.alloc(max_rows * 4)?,
            pos: gpu.alloc(max_rows * 4)?,
            seqs: gpu.alloc(max_rows * 4)?,
            idx: gpu.alloc(max_seqs * 4)?,
            next: gpu.alloc(max_seqs * 4)?,
            cos: gpu.upload(&cos)?,
            sin: gpu.upload(&sin)?,
            gpu,
            config: c,
            weights,
            scratch,
            graphs: HashMap::new(),
            capacity,
            max_seqs,
            max_rows,
            max_blocks,
            blocks,
            admit: max_seqs,
            prefill: max_rows,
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

    /// The slots' block tables, written to the device after sequences join or leave
    pub fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error> {
        if slots.len() > self.max_seqs {
            return Err(Error::CacheFull(format!("{} slots of {}", slots.len(), self.max_seqs)));
        }
        let mut tables = vec![0i32; self.max_seqs * self.max_blocks];
        for (i, s) in slots.iter().enumerate() {
            if s.blocks.len() > self.max_blocks {
                return Err(Error::CacheFull(format!("a sequence of {} blocks", s.blocks.len())));
            }
            tables[i * self.max_blocks..i * self.max_blocks + s.blocks.len()].copy_from_slice(&s.blocks);
        }
        self.gpu.wait()?;
        self.gpu.write(&self.tables, &tables)
    }

    /// One step: every row's token fed at its position, then the next token chosen for each row of `outputs` (row
    /// indices, at most one a sequence) and returned in that order. A step whose rows are exactly its outputs (every
    /// sequence decoding) is replayed as a CUDA graph. The caller keeps positions below `capacity` and each sequence's
    /// blocks enough for them.
    pub fn step(&mut self, rows: &[Row], outputs: &[usize]) -> Result<Vec<u32>, Error> {
        let (r, o) = (rows.len(), outputs.len());
        if r == 0 || r > self.max_rows || o == 0 || o > self.max_seqs {
            return Err(Error::Format(format!(
                "a step of {r} rows (1 to {}) and {o} outputs (1 to {})",
                self.max_rows, self.max_seqs
            )));
        }
        let tokens: Vec<f32> = rows.iter().map(|w| w.token as f32).collect();
        let pos: Vec<f32> = rows.iter().map(|w| w.pos as f32).collect();
        let seqs: Vec<i32> = rows.iter().map(|w| w.slot as i32).collect();
        let idx: Vec<i32> = outputs.iter().map(|&i| i as i32).collect();
        self.gpu.wait()?;
        self.gpu.write(&self.tokens, &tokens)?;
        self.gpu.write(&self.pos, &pos)?;
        self.gpu.write(&self.seqs, &seqs)?;
        self.gpu.write(&self.idx, &idx)?;
        if self.use_graphs && r == o {
            if !self.graphs.contains_key(&r) {
                self.gpu.begin_capture()?;
                let launched = self.launch_step(r, o);
                let graph = self.gpu.end_capture();
                launched?;
                self.graphs.insert(r, graph?);
            }
            let g = self.graphs.remove(&r).unwrap();
            let replayed = self.gpu.replay(&g);
            self.graphs.insert(r, g);
            replayed?;
        } else {
            self.launch_step(r, o)?;
        }
        let mut out = vec![0f32; o];
        self.gpu.wait()?;
        self.gpu.read(&self.next, &mut out)?;
        Ok(out.iter().map(|&t| t as u32).collect())
    }

    /// The last step's logits for output `i`
    pub fn logits(&self, i: usize) -> Result<Vec<f32>, Error> {
        let v = self.config.vocab;
        let mut all = vec![0f32; (i + 1) * v];
        self.gpu.wait()?;
        self.gpu.read(&self.scratch["logits"], &mut all)?;
        Ok(all[i * v..].to_vec())
    }

    // A projection for b rows: its own kernel, or split-K parts and their sum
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

    // A step's launches for r rows and o outputs, in llama_batch.nova's order
    fn launch_step(&mut self, r: usize, o: usize) -> Result<(), Error> {
        let c = self.config.clone();
        let (hd, kv) = (c.head_dim, c.kv_heads);
        let qkv = (c.heads + 2 * kv) * hd;
        let eps = Arg::F32(c.eps);
        let i = |n: usize| Arg::I32(n as i32);
        let (ru, ou, nb) = (r as u32, o as u32, c.vocab.div_ceil(1024));
        let (tokens, pos, seqs, tables) = (
            Arg::Ptr(self.tokens.ptr),
            Arg::Ptr(self.pos.ptr),
            Arg::Ptr(self.seqs.ptr),
            Arg::Ptr(self.tables.ptr),
        );
        let (cos, sin) = (Arg::Ptr(self.cos.ptr), Arg::Ptr(self.sin.ptr));
        let pool = (Arg::Ptr(self.keys.ptr), Arg::Ptr(self.values.ptr));
        let (chunk, parts) = split_plan(self.capacity);
        let args = [self.w("model.embed_tokens.weight")?, tokens, self.s("x"), i(c.hidden)];
        self.gpu.launch("embed_b", (cdiv(c.hidden, 64), ru, 1), &args)?;
        for l in 0..c.layers {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            let args = [
                self.s("x"),
                self.w(&p("input_layernorm.weight"))?,
                self.s("xn"),
                i(c.hidden),
                eps,
            ];
            self.gpu.launch("rmsnorm_b", (ru, 1, 1), &args)?;
            let (w, xn, q) = (self.w(&p("qkv"))?, self.s("xn"), self.s("qkv"));
            self.project(Kind::Set, w, xn, q, qkv, c.hidden, r)?;
            let args = [
                q,
                cos,
                sin,
                pos,
                seqs,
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
            self.gpu.launch("rope_store_b", ((c.heads + kv) as u32, ru, 1), &args)?;
            let args = [
                q,
                pool.0,
                pool.1,
                tables,
                pos,
                seqs,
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
                .launch("attend_split_b", (parts as u32, c.heads as u32, ru), &args)?;
            let args = [
                self.s("pm"),
                self.s("pl"),
                self.s("pacc"),
                self.s("att"),
                i(parts),
                i(c.heads),
                i(hd),
            ];
            self.gpu.launch("attend_combine_b", (c.heads as u32, ru, 1), &args)?;
            let (w, att, x) = (self.w(&p("self_attn.o_proj.weight"))?, self.s("att"), self.s("x"));
            self.project(Kind::Add, w, att, x, c.hidden, c.heads * hd, r)?;
            let args = [
                self.s("x"),
                self.w(&p("post_attention_layernorm.weight"))?,
                self.s("xn"),
                i(c.hidden),
                eps,
            ];
            self.gpu.launch("rmsnorm_b", (ru, 1, 1), &args)?;
            let gu_rows = 2 * c.intermediate;
            let (w, xn, gu) = (self.w(&p("gate_up"))?, self.s("xn"), self.s("gu"));
            self.project(Kind::Set, w, xn, gu, gu_rows, c.hidden, r)?;
            let (w, x) = (self.w(&p("mlp.down_proj.weight"))?, self.s("x"));
            self.project(Kind::SwiGlu, w, gu, x, c.hidden, c.intermediate, r)?;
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
        self.gpu.launch("rmsnorm_b", (ru, 1, 1), &args)?;
        // Only the rows that need a next token go through the output layer
        let args = [self.s("xn"), Arg::Ptr(self.idx.ptr), self.s("gathered"), i(c.hidden)];
        self.gpu.launch("gather_rows_b", (cdiv(c.hidden, 1024), ou, 1), &args)?;
        let (w, g, logits) = (self.w(head)?, self.s("gathered"), self.s("logits"));
        self.project(Kind::Set, w, g, logits, c.vocab, c.hidden, o)?;
        let args = [self.s("logits"), self.s("best"), self.s("at"), i(c.vocab), i(nb)];
        self.gpu.launch("argmax_blocks_b", (nb as u32, ou, 1), &args)?;
        let args = [self.s("best"), self.s("at"), Arg::Ptr(self.next.ptr), i(nb)];
        self.gpu.launch("argmax_final_b", (ou, 1, 1), &args)?;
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
            &mut self.tokens,
            &mut self.pos,
            &mut self.seqs,
            &mut self.idx,
            &mut self.next,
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
    pub tokens: usize,    // tokens fed (prompts and generated)
    pub batch_sum: usize, // sequences in each step, summed: over steps, the mean batch
    pub peak_batch: usize,
    pub first_token: Vec<f64>, // each request's seconds from its admission to its first generated token
    pub seconds: f64,
}

struct Active {
    request: usize,
    blocks: Vec<i32>,
    fed: usize,        // tokens in its cache
    next: Option<u32>, // the token it chose last step, to feed next
    admitted: f64,     // seconds into the run
}

/// What `serve` drives: the GPU, or in tests a stand-in on the CPU
pub trait Batcher {
    /// (positions a sequence may reach, blocks in the pool, sequences at once, rows a step, prompt tokens a step)
    fn limits(&self) -> (usize, usize, usize, usize, usize);
    /// The slots' blocks, after sequences join or leave (slot i is row seqs' i)
    fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error>;
    /// One step: the rows fed, the next token of each output row returned
    fn step(&mut self, rows: &[Row], outputs: &[usize]) -> Result<Vec<u32>, Error>;
    /// Everything launched, finished
    fn finish(&mut self) -> Result<(), Error>;
}

impl Batcher for GpuBatch {
    fn limits(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.capacity,
            self.blocks,
            self.admit.min(self.max_seqs),
            self.max_rows,
            self.prefill.max(1),
        )
    }
    fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error> {
        GpuBatch::set_slots(self, slots)
    }
    fn step(&mut self, rows: &[Row], outputs: &[usize]) -> Result<Vec<u32>, Error> {
        GpuBatch::step(self, rows, outputs)
    }
    fn finish(&mut self) -> Result<(), Error> {
        self.gpu.wait()
    }
}

/// Called after each step for each output: (the batcher, its request, the output row's position, the output index)
pub type StepCheck<'a, B> = dyn FnMut(&B, usize, usize, usize) -> Result<(), Error> + 'a;

/// Every request served to the end, its slots and blocks reused as requests finish. A request is admitted in
/// submission order when a slot is free and its worst case fits in the free blocks (so nothing is ever preempted).
/// Each step feeds every decoding sequence its last token, then gives prompts the rows left, up to `prefill` tokens a
/// sequence; a sequence whose fed tokens reach the end of its prompt in a step gets its next token from that step.
/// `check`, if given, is called after each step for each output to compare logits.
pub fn serve<B: Batcher>(
    gpu: &mut B,
    requests: &[Request],
    mut check: Option<&mut StepCheck<B>>,
) -> Result<Served, Error> {
    let (capacity, blocks, most, max_rows, prefill) = gpu.limits();
    let mut free: Vec<i32> = (0..blocks as i32).rev().collect();
    let mut waiting: std::collections::VecDeque<usize> = (0..requests.len()).collect();
    let mut active: Vec<Active> = Vec::new();
    let mut served = Served {
        outputs: vec![Vec::new(); requests.len()],
        first_token: vec![0.0; requests.len()],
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
    if most > max_rows {
        return Err(Error::Format(format!(
            "{most} sequences at once need at least as many rows a step, not {max_rows}"
        )));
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
                admitted: t0.elapsed().as_secs_f64(),
            });
            changed = true;
        }
        if changed {
            let slots: Vec<Slot> = active
                .iter()
                .map(|a| Slot {
                    blocks: a.blocks.clone(),
                })
                .collect();
            gpu.set_slots(&slots)?;
            changed = false;
        }
        // Decoding sequences first, a row each; then prompts, in admission order, with the rows left
        let mut rows: Vec<Row> = Vec::new();
        let mut taken = vec![0usize; active.len()];
        for (i, a) in active.iter().enumerate() {
            if let Some(t) = a.next {
                rows.push(Row {
                    slot: i,
                    pos: a.fed,
                    token: t,
                });
                taken[i] = 1;
            }
        }
        for (i, a) in active.iter().enumerate() {
            if a.next.is_none() {
                let prompt = &requests[a.request].prompt;
                let room = max_rows - rows.len();
                let take = (prompt.len() - a.fed).min(prefill).min(room);
                for (k, &token) in prompt[a.fed..a.fed + take].iter().enumerate() {
                    rows.push(Row {
                        slot: i,
                        pos: a.fed + k,
                        token,
                    });
                }
                taken[i] = take;
            }
        }
        // A sequence's last row gives its next token if its fed tokens then reach the end of its prompt
        let mut outputs = Vec::new();
        let mut owner = Vec::new();
        let mut last: Vec<Option<usize>> = vec![None; active.len()];
        for (k, w) in rows.iter().enumerate() {
            last[w.slot] = Some(k);
        }
        for (i, a) in active.iter().enumerate() {
            if let Some(k) = last[i]
                && a.fed + taken[i] >= requests[a.request].prompt.len()
            {
                outputs.push(k);
                owner.push(i);
            }
        }
        let chosen = if outputs.is_empty() {
            // only prompt rows that do not yet reach their prompts' ends: still a step, with a dummy output
            gpu.step(&rows, &[rows.len() - 1])?;
            Vec::new()
        } else {
            gpu.step(&rows, &outputs)?
        };
        served.steps += 1;
        served.tokens += rows.len();
        served.batch_sum += active.len();
        served.peak_batch = served.peak_batch.max(active.len());
        if let Some(check) = check.as_mut() {
            for (o, &i) in owner.iter().enumerate() {
                let a = &active[i];
                check(gpu, a.request, rows[outputs[o]].pos, o)?;
            }
        }
        let now = t0.elapsed().as_secs_f64();
        let mut finished = Vec::new();
        for (i, a) in active.iter_mut().enumerate() {
            a.fed += taken[i];
            if let Some(o) = owner.iter().position(|&j| j == i) {
                let out = &mut served.outputs[a.request];
                if out.is_empty() {
                    served.first_token[a.request] = now - a.admitted;
                }
                out.push(chosen[o]);
                a.next = Some(chosen[o]);
                if out.len() == requests[a.request].max_tokens {
                    finished.push(i);
                }
            }
        }
        // Finished ones leave from the highest slot down: each swap_remove moves the last slot into the freed one,
        // and the last is never one still to be removed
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
    // lives in the pool, not in the slot), and a row's next token is a hash of every token its sequence has been fed
    // up to it. A row fed at the wrong position, a slot that took another's token, or an output for the wrong row
    // gives different tokens.
    struct Fake {
        limits: (usize, usize, usize, usize, usize),
        slots: Vec<Slot>,
        fed: HashMap<i32, Vec<u32>>,
    }

    impl Fake {
        fn new(most: usize, rows: usize, prefill: usize) -> Fake {
            Fake {
                limits: (128, 64, most, rows, prefill),
                slots: Vec::new(),
                fed: Default::default(),
            }
        }
    }

    fn hash(h: &[u32]) -> u32 {
        let mut x: u64 = 1469598103934665603;
        for &v in h {
            x = (x ^ v as u64).wrapping_mul(1099511628211);
        }
        (x % 50_000) as u32
    }

    impl Batcher for Fake {
        fn limits(&self) -> (usize, usize, usize, usize, usize) {
            self.limits
        }
        fn set_slots(&mut self, slots: &[Slot]) -> Result<(), Error> {
            self.slots = slots.to_vec();
            Ok(())
        }
        fn step(&mut self, rows: &[Row], outputs: &[usize]) -> Result<Vec<u32>, Error> {
            let mut after = Vec::new();
            for w in rows {
                let h = self.fed.entry(self.slots[w.slot].blocks[0]).or_default();
                // a reused block starts a new sequence: its old tokens are past the new one's positions
                h.truncate(w.pos);
                assert_eq!(h.len(), w.pos, "a row fed at the wrong position");
                h.push(w.token);
                after.push(hash(h));
            }
            Ok(outputs.iter().map(|&k| after[k]).collect())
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
                serve(&mut Fake::new(1, 1, 1), std::slice::from_ref(r), None)
                    .unwrap()
                    .outputs
                    .remove(0)
            })
            .collect();
        for (most, rows, prefill) in [(1, 1, 1), (2, 2, 1), (3, 8, 4), (5, 5, 100), (8, 16, 3), (12, 64, 100)] {
            let served = serve(&mut Fake::new(most, rows, prefill), &reqs, None).unwrap();
            assert_eq!(
                served.outputs, alone,
                "{most} at once, {rows} rows a step, prompts {prefill} at a time"
            );
            assert!(served.peak_batch <= most);
            let fed: usize = reqs.iter().map(|r| r.prompt.len() + r.max_tokens - 1).sum();
            assert_eq!(
                served.tokens, fed,
                "every request fed its prompt and all but its last token"
            );
        }
    }

    #[test]
    fn a_prompt_in_one_step_takes_fewer_steps() {
        let reqs = requests();
        let one = serve(&mut Fake::new(4, 64, 1), &reqs, None).unwrap();
        let all = serve(&mut Fake::new(4, 64, 100), &reqs, None).unwrap();
        assert_eq!(one.outputs, all.outputs);
        assert!(
            all.steps < one.steps,
            "{} steps with prefill, {} without",
            all.steps,
            one.steps
        );
    }

    #[test]
    fn split_k_gives_small_projections_parts() {
        // SmolLM2-135M's projections at one block of 16 rows: (rows, columns) -> (columns a part, parts)
        assert_eq!(split_k(576, 1536, 1), (256, 6)); // down: 36 tiles, 6 parts
        assert_eq!(split_k(576, 576, 1), (128, 5)); // output projection
        assert_eq!(split_k(960, 576, 1), (192, 3)); // q/k/v
        assert_eq!(split_k(3072, 576, 1), (320, 2)); // gate/up
        assert_eq!(split_k(49152, 576, 1), (576, 1)); // the output layer: enough tiles already
        assert_eq!(split_k(576, 1536, 2), (512, 3)); // a second block of rows, half the parts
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
        let served = serve(&mut Fake::new(32, 64, 16), &reqs, None).unwrap();
        assert_eq!(served.peak_batch, 12);
        assert!(served.outputs.iter().all(|o| o.len() == 10));
    }
}
