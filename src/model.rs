//! The Llama forward pass (SmolLM2, TinyLlama, Llama 2 and 3): RMSNorm, rotary positions (RoPE), grouped-query
//! attention and a SwiGLU MLP, one token at a time, reading the weights where they lie in a mapped `.nvw` file.
//! Arithmetic is f32; bf16 and f16 weights are converted as they are read (exactly: they are f32's top bits).
//!
//! For each layer, with x the token's hidden state (hidden_size values):
//! ```text
//!   h = rmsnorm(x) * input_layernorm
//!   q, k, v = Wq h, Wk h, Wv h          q: heads x head_dim; k, v: kv_heads x head_dim (grouped-query attention)
//!   q, k = rope(q, pos), rope(k, pos)   each head's pair (i, i + head_dim/2) rotated by pos * theta^(-2i/head_dim)
//!   cache k, v at pos
//!   o = Wo [softmax(q_h . K / sqrt(head_dim)) V for each head h, which reads kv head h / (heads / kv_heads)]
//!   x = x + o
//!   x = x + Wdown (silu(Wgate h2) * Wup h2),   h2 = rmsnorm(x) * post_attention_layernorm
//! ```
//! then logits = Wlm rmsnorm(x) * norm, where Wlm is the embedding matrix when the embeddings are tied.

use crate::Error;
use crate::json::Json;
use crate::weights::{Dtype, TensorRef, WeightsFile};

/// What config.json says of the model's shape
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub tied: bool,
    pub max_positions: usize,
    pub eos: Option<u32>,
}

impl Config {
    pub fn from_json(text: &str) -> Result<Config, Error> {
        let bad = |why: String| Error::Format(format!("config.json: {why}"));
        let c = Json::parse(text).map_err(|e| bad(e.to_string()))?;
        if c.get("model_type").and_then(Json::as_str) != Some("llama") {
            return Err(bad(
                "only Llama-architecture models are supported (model_type \"llama\")".into(),
            ));
        }
        let num = |k: &str| {
            c.get(k)
                .and_then(Json::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| bad(format!("no {k}")))
        };
        let (hidden, heads) = (num("hidden_size")?, num("num_attention_heads")?);
        let kv_heads = num("num_key_value_heads").unwrap_or(heads);
        if heads == 0 || kv_heads == 0 || hidden % heads != 0 || heads % kv_heads != 0 {
            return Err(bad(
                "the heads do not divide the hidden size, or the KV heads the heads".into(),
            ));
        }
        if c.get("rope_scaling").is_some_and(|s| *s != Json::Null) {
            return Err(bad("rope_scaling is not supported yet".into()));
        }
        Ok(Config {
            hidden,
            layers: num("num_hidden_layers")?,
            heads,
            kv_heads,
            head_dim: hidden / heads,
            intermediate: num("intermediate_size")?,
            vocab: num("vocab_size")?,
            rope_theta: c.get("rope_theta").and_then(Json::as_f64).unwrap_or(10000.0) as f32,
            eps: c.get("rms_norm_eps").and_then(Json::as_f64).unwrap_or(1e-6) as f32,
            tied: c.get("tie_word_embeddings").and_then(Json::as_bool).unwrap_or(false),
            max_positions: num("max_position_embeddings").unwrap_or(2048),
            eos: c.get("eos_token_id").and_then(Json::as_u64).map(|n| n as u32),
        })
    }

    /// KV values a token adds to the cache: keys and values, for every layer and KV head
    pub fn kv_per_token(&self) -> usize {
        2 * self.layers * self.kv_heads * self.head_dim
    }
}

/// A model: its configuration and its weights file, checked against each other
pub struct Model {
    pub config: Config,
    weights: WeightsFile,
}

fn tensor<'a>(w: &'a WeightsFile, name: &str) -> TensorRef<'a> {
    w.tensor(name).expect("Model::new checked every tensor")
}

impl Model {
    /// The model in a weights file: every tensor the configuration needs, of the shape it needs
    pub fn new(weights: WeightsFile) -> Result<Model, Error> {
        let config = Config::from_json(weights.config()?)?;
        let c = &config;
        let (h, kv, im) = (c.hidden, c.kv_heads * c.head_dim, c.intermediate);
        let mut want: Vec<(String, Vec<usize>)> = vec![
            ("model.embed_tokens.weight".into(), vec![c.vocab, h]),
            ("model.norm.weight".into(), vec![h]),
        ];
        if !c.tied {
            want.push(("lm_head.weight".into(), vec![c.vocab, h]));
        }
        for l in 0..c.layers {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            want.extend([
                (p("input_layernorm.weight"), vec![h]),
                (p("post_attention_layernorm.weight"), vec![h]),
                (p("self_attn.q_proj.weight"), vec![h, h]),
                (p("self_attn.k_proj.weight"), vec![kv, h]),
                (p("self_attn.v_proj.weight"), vec![kv, h]),
                (p("self_attn.o_proj.weight"), vec![h, h]),
                (p("mlp.gate_proj.weight"), vec![im, h]),
                (p("mlp.up_proj.weight"), vec![im, h]),
                (p("mlp.down_proj.weight"), vec![h, im]),
            ]);
        }
        for (name, shape) in &want {
            let t = weights
                .tensor(name)
                .ok_or_else(|| Error::Format(format!("the weights have no tensor '{name}'")))?;
            if t.shape != shape.as_slice() || t.dtype == Dtype::U8 {
                return Err(Error::Format(format!(
                    "'{name}' is {:?} {:?}; the configuration needs {shape:?}",
                    t.dtype, t.shape
                )));
            }
        }
        Ok(Model { config, weights })
    }

    pub fn weights(&self) -> &WeightsFile {
        &self.weights
    }

    fn w(&self, name: &str) -> TensorRef<'_> {
        tensor(&self.weights, name)
    }

    fn layer(&self, l: usize, s: &str) -> TensorRef<'_> {
        self.w(&format!("model.layers.{l}.{s}"))
    }

    /// The logits of the token after `token`, at position pos, appending its keys and values to cache
    pub fn forward(&self, token: u32, cache: &mut KvCache) -> Vec<f32> {
        let c = &self.config;
        let pos = cache.len;
        assert!(pos < cache.capacity, "the KV cache is full ({} tokens)", cache.capacity);
        let (hd, kvd) = (c.head_dim, c.kv_heads * c.head_dim);
        let group = c.heads / c.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let embed = self.w("model.embed_tokens.weight");
        let mut x = row(&embed, token as usize, c.hidden);
        let (mut h, mut q, mut k, mut v) = (vec![0.0; c.hidden], vec![0.0; c.hidden], vec![0.0; kvd], vec![0.0; kvd]);
        let (mut att, mut o) = (vec![0.0; c.hidden], vec![0.0; c.hidden]);
        let (mut gate, mut up) = (vec![0.0; c.intermediate], vec![0.0; c.intermediate]);
        let mut scores = vec![0.0f32; pos + 1];
        let (cos, sin) = rope_angles(pos, hd, c.rope_theta);

        for l in 0..c.layers {
            rmsnorm(&x, &self.layer(l, "input_layernorm.weight"), c.eps, &mut h);
            matvec(&self.layer(l, "self_attn.q_proj.weight"), &h, &mut q);
            matvec(&self.layer(l, "self_attn.k_proj.weight"), &h, &mut k);
            matvec(&self.layer(l, "self_attn.v_proj.weight"), &h, &mut v);
            for head in q.chunks_exact_mut(hd).chain(k.chunks_exact_mut(hd)) {
                rope(head, &cos, &sin);
            }
            cache.store(l, pos, &k, &v);

            for head in 0..c.heads {
                let kvh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                for (t, s) in scores.iter_mut().enumerate() {
                    *s = dot(qh, cache.key(l, t, kvh)) * scale;
                }
                softmax(&mut scores);
                let out = &mut att[head * hd..(head + 1) * hd];
                out.iter_mut().for_each(|a| *a = 0.0);
                for (t, &p) in scores.iter().enumerate() {
                    for (a, &vv) in out.iter_mut().zip(cache.value(l, t, kvh)) {
                        *a += p * vv;
                    }
                }
            }
            matvec(&self.layer(l, "self_attn.o_proj.weight"), &att, &mut o);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

            rmsnorm(&x, &self.layer(l, "post_attention_layernorm.weight"), c.eps, &mut h);
            matvec(&self.layer(l, "mlp.gate_proj.weight"), &h, &mut gate);
            matvec(&self.layer(l, "mlp.up_proj.weight"), &h, &mut up);
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = *g / (1.0 + (-*g).exp()) * u; // silu(gate) * up
            }
            matvec(&self.layer(l, "mlp.down_proj.weight"), &gate, &mut o);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        }
        cache.len += 1;
        rmsnorm(&x.clone(), &self.w("model.norm.weight"), c.eps, &mut x);
        let head = if c.tied { embed } else { self.w("lm_head.weight") };
        let mut logits = vec![0.0; c.vocab];
        matvec(&head, &x, &mut logits);
        logits
    }

    /// The logits after each of tokens, fed in order from the cache's current position
    pub fn prefill(&self, tokens: &[u32], cache: &mut KvCache) -> Vec<Vec<f32>> {
        tokens.iter().map(|&t| self.forward(t, cache)).collect()
    }

    /// Greedy generation: up to n tokens after the prompt, stopping at the end-of-sequence token
    pub fn generate_greedy(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut cache = KvCache::new(&self.config, prompt.len() + n);
        let mut logits = self.prefill(prompt, &mut cache).pop().unwrap_or_default();
        let mut out = Vec::new();
        for _ in 0..n {
            let next = argmax(&logits) as u32;
            out.push(next);
            if Some(next) == self.config.eos {
                break;
            }
            logits = self.forward(next, &mut cache);
        }
        out
    }
}

/// The keys and values of every token so far, contiguous: [layer][position][kv head][head dim], for capacity
/// positions, allocated up front (the baseline the paged cache of L3 is measured against)
pub struct KvCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    pub len: usize,
    pub capacity: usize,
    kv_dim: usize,
    head_dim: usize,
}

impl KvCache {
    pub fn new(c: &Config, capacity: usize) -> KvCache {
        let kv_dim = c.kv_heads * c.head_dim;
        let n = c.layers * capacity * kv_dim;
        KvCache {
            keys: vec![0.0; n],
            values: vec![0.0; n],
            len: 0,
            capacity,
            kv_dim,
            head_dim: c.head_dim,
        }
    }

    /// The bytes it holds
    pub fn bytes(&self) -> usize {
        (self.keys.len() + self.values.len()) * 4
    }

    fn at(&self, layer: usize, pos: usize) -> usize {
        (layer * self.capacity + pos) * self.kv_dim
    }

    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let i = self.at(layer, pos);
        self.keys[i..i + self.kv_dim].copy_from_slice(k);
        self.values[i..i + self.kv_dim].copy_from_slice(v);
    }

    fn key(&self, layer: usize, pos: usize, head: usize) -> &[f32] {
        let i = self.at(layer, pos) + head * self.head_dim;
        &self.keys[i..i + self.head_dim]
    }

    fn value(&self, layer: usize, pos: usize, head: usize) -> &[f32] {
        let i = self.at(layer, pos) + head * self.head_dim;
        &self.values[i..i + self.head_dim]
    }
}

pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn softmax(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    v.iter_mut().for_each(|x| *x /= sum);
}

/// x scaled to unit root-mean-square, times weight, as Llama's RMSNorm: x / sqrt(mean(x^2) + eps) * w
fn rmsnorm(x: &[f32], weight: &TensorRef, eps: f32, out: &mut [f32]) {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    for (i, (o, v)) in out.iter_mut().zip(x).enumerate() {
        *o = v * inv * weight.get(i);
    }
}

/// The cosines and sines of RoPE's angles at pos: pos * theta^(-2i/head_dim) for i < head_dim/2
fn rope_angles(pos: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    (0..half)
        .map(|i| {
            let freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
            let a = pos as f32 * freq;
            (a.cos(), a.sin())
        })
        .unzip()
}

/// One head rotated, as Hugging Face's Llama does it (rotate_half): element i pairs with i + head_dim/2
fn rope(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let (a, b) = (head[i], head[i + half]);
        head[i] = a * cos[i] - b * sin[i];
        head[i + half] = b * cos[i] + a * sin[i];
    }
}

const LANES: usize = 8;

/// Eight running sums, so the loop compiles to SIMD (as NovaDB's distance kernels)
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    let chunks = a.len() / LANES;
    for c in 0..chunks {
        let (x, y) = (&a[c * LANES..c * LANES + LANES], &b[c * LANES..c * LANES + LANES]);
        for l in 0..LANES {
            sums[l] += x[l] * y[l];
        }
    }
    let mut total: f32 = sums.iter().sum();
    for i in chunks * LANES..a.len() {
        total += a[i] * b[i];
    }
    total
}

/// Row r of a [rows, cols] tensor, as f32
fn row(t: &TensorRef, r: usize, cols: usize) -> Vec<f32> {
    (0..cols).map(|j| t.get(r * cols + j)).collect()
}

/// out = W x, W [out, in] row-major: each output a dot product of one row with x, the layout decoding reads
fn matvec(w: &TensorRef, x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    debug_assert_eq!(w.len(), out.len() * cols);
    match w.dtype {
        Dtype::F32 => {
            let rows = w.f32s().expect("an f32 section is aligned");
            for (o, r) in out.iter_mut().zip(rows.chunks_exact(cols)) {
                *o = dot(r, x);
            }
        }
        Dtype::BF16 => {
            let rows = w.u16s().expect("a bf16 section is aligned");
            for (o, r) in out.iter_mut().zip(rows.chunks_exact(cols)) {
                *o = dot_bf16(r, x);
            }
        }
        _ => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = (0..cols).map(|j| w.get(i * cols + j) * x[j]).sum();
            }
        }
    }
}

/// A bf16 row (its bits) dotted with x: each weight widened to f32, exactly, by a shift
fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    let mut sums = [0.0f32; LANES];
    let chunks = w.len() / LANES;
    for c in 0..chunks {
        let (a, b) = (&w[c * LANES..c * LANES + LANES], &x[c * LANES..c * LANES + LANES]);
        for l in 0..LANES {
            sums[l] += f32::from_bits((a[l] as u32) << 16) * b[l];
        }
    }
    let mut total: f32 = sums.iter().sum();
    for i in chunks * LANES..w.len() {
        total += f32::from_bits((w[i] as u32) << 16) * x[i];
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_rotates_pairs_and_keeps_length() {
        let mut v: Vec<f32> = (0..8).map(|i| i as f32 + 1.0).collect();
        let before = dot(&v, &v);
        let (cos, sin) = rope_angles(3, 8, 10000.0);
        rope(&mut v, &cos, &sin);
        assert!((dot(&v, &v) - before).abs() < 1e-3, "a rotation keeps the length");
        // pair 0 is (v[0], v[4]) = (1, 5) rotated by 3 radians (frequency 1)
        let (c, s) = (3f32.cos(), 3f32.sin());
        assert!((v[0] - (c - 5.0 * s)).abs() < 1e-5 && (v[4] - (5.0 * c + s)).abs() < 1e-5);
        let (cos0, sin0) = rope_angles(0, 8, 10000.0);
        assert!(
            cos0.iter().all(|&c| c == 1.0) && sin0.iter().all(|&s| s == 0.0),
            "position 0 is not rotated"
        );
    }

    #[test]
    fn softmax_and_kernels() {
        let mut s = vec![1.0, 2.0, 3.0];
        softmax(&mut s);
        assert!((s.iter().sum::<f32>() - 1.0).abs() < 1e-6 && s[2] > s[1] && s[1] > s[0]);
        let x: Vec<f32> = (0..19).map(|i| i as f32 * 0.25).collect();
        let w: Vec<u16> = (0..19).map(|i| ((i as f32 - 9.0).to_bits() >> 16) as u16).collect();
        let want: f32 = (0..19).map(|i| (i as f32 - 9.0) * x[i]).sum();
        assert!((dot_bf16(&w, &x) - want).abs() < 1e-4);
        assert_eq!(argmax(&[0.5, 3.0, -1.0, 3.0]), 1, "the first of equal maxima");
    }
}
