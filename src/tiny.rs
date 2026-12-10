//! A tiny Llama model with random weights, for tests that need a whole model but not a good one: 2 layers, a hidden
//! size of 32, grouped-query attention (4 query heads, 2 KV heads), and a byte-level tokenizer of the 256 bytes and
//! a few merges, so any text tokenizes. Its weights are drawn from a seed, so the same seed gives the same file and
//! the same generated text. A few hundred KiB: small enough to commit beside the tests that use it (NovaComp's).

use crate::Error;
use crate::weights::{self, Dtype, Section};
use std::path::Path;

/// SplitMix64, as NovaDB's: deterministic, no crate
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    // uniform in [-a, a)
    fn uniform(&mut self, a: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
}

const HIDDEN: usize = 32;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const MLP: usize = 64;
const MERGES: [&str; 6] = ["Ġ t", "h e", "Ġt he", "Ġ a", "i n", "o n"];

/// The tokenizer.json: GPT-2's byte table as the vocabulary, a few merges, and <|endoftext|>
fn tokenizer() -> (String, usize) {
    let mut vocab: Vec<String> = Vec::new();
    let mut next = 256u32;
    for b in 0..=255u32 {
        let printable =
            (b'!' as u32..=b'~' as u32).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        let c = if printable {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
        vocab.push(c.to_string());
    }
    for m in MERGES {
        vocab.push(m.replace(' ', ""));
    }
    let escape = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let entries: Vec<String> = vocab
        .iter()
        .enumerate()
        .map(|(i, v)| format!("\"{}\": {i}", escape(v)))
        .collect();
    let merges: Vec<String> = MERGES.iter().map(|m| format!("\"{m}\"")).collect();
    let eos = vocab.len();
    let json = format!(
        "{{\"added_tokens\": [{{\"id\": {eos}, \"content\": \"<|endoftext|>\", \"special\": true}}],\
         \"pre_tokenizer\": {{\"type\": \"ByteLevel\"}},\
         \"model\": {{\"type\": \"BPE\", \"vocab\": {{{}}}, \"merges\": [{}]}}}}",
        entries.join(","),
        merges.join(",")
    );
    (json, eos + 1)
}

/// Writes the tiny model, drawn from seed, to a weights file at path
pub fn write(path: &Path, seed: u64) -> Result<(), Error> {
    write_as(path, seed, false)
}

/// The same, its tensors stored as bf16 when `bf16` (each f32 rounded to the nearest), as a real model's are: for the
/// GPU's bf16 path, which then reads exactly the weights the CPU does
pub fn write_as(path: &Path, seed: u64, bf16: bool) -> Result<(), Error> {
    let (tok, vocab) = tokenizer();
    let head_dim = HIDDEN / HEADS;
    let config = format!(
        "{{\"model_type\": \"llama\", \"hidden_size\": {HIDDEN}, \"num_hidden_layers\": {LAYERS}, \
         \"num_attention_heads\": {HEADS}, \"num_key_value_heads\": {KV_HEADS}, \"intermediate_size\": {MLP}, \
         \"vocab_size\": {vocab}, \"rope_theta\": 10000.0, \"rms_norm_eps\": 1e-5, \"tie_word_embeddings\": true, \
         \"max_position_embeddings\": 512, \"eos_token_id\": {}}}",
        vocab - 1
    );
    let mut rng = Rng(seed);
    // (name, dtype, shape, bytes): norms near 1, matrices uniform with the variance of their fan-in
    let mut owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = vec![
        ("config.json".into(), Dtype::U8, vec![config.len()], config.into_bytes()),
        ("tokenizer.json".into(), Dtype::U8, vec![tok.len()], tok.into_bytes()),
    ];
    let mut tensor = |name: String, shape: Vec<usize>, norm: bool| {
        let n: usize = shape.iter().product();
        let scale = 1.7 / (*shape.last().unwrap() as f32).sqrt();
        let values: Vec<f32> = (0..n)
            .map(|_| {
                if norm {
                    1.0 + rng.uniform(0.1)
                } else {
                    rng.uniform(scale)
                }
            })
            .collect();
        let (dtype, bytes): (Dtype, Vec<u8>) = if bf16 {
            let b = values.iter().flat_map(|&x| weights::f32_to_bf16(x).to_le_bytes());
            (Dtype::BF16, b.collect())
        } else {
            (Dtype::F32, values.iter().flat_map(|x| x.to_le_bytes()).collect())
        };
        owned.push((name, dtype, shape, bytes));
    };
    let (kv, h) = (KV_HEADS * head_dim, HIDDEN);
    tensor("model.embed_tokens.weight".into(), vec![vocab, h], false);
    tensor("model.norm.weight".into(), vec![h], true);
    for l in 0..LAYERS {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        tensor(p("input_layernorm.weight"), vec![h], true);
        tensor(p("post_attention_layernorm.weight"), vec![h], true);
        tensor(p("self_attn.q_proj.weight"), vec![h, h], false);
        tensor(p("self_attn.k_proj.weight"), vec![kv, h], false);
        tensor(p("self_attn.v_proj.weight"), vec![kv, h], false);
        tensor(p("self_attn.o_proj.weight"), vec![h, h], false);
        tensor(p("mlp.gate_proj.weight"), vec![MLP, h], false);
        tensor(p("mlp.up_proj.weight"), vec![MLP, h], false);
        tensor(p("mlp.down_proj.weight"), vec![h, MLP], false);
    }
    weights::write(
        path,
        owned.iter().map(|(name, dtype, shape, bytes)| Section {
            name,
            dtype: *dtype,
            shape: shape.clone(),
            bytes: bytes.as_slice().into(),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Model, Tokenizer, WeightsFile};

    #[test]
    fn a_tiny_model_runs_and_is_reproducible() {
        let dir = std::env::temp_dir();
        let (a, b) = (
            dir.join(format!("tiny-a-{}.nvw", std::process::id())),
            dir.join(format!("tiny-b-{}.nvw", std::process::id())),
        );
        write(&a, 7).unwrap();
        write(&b, 7).unwrap();
        assert_eq!(
            std::fs::read(&a).unwrap(),
            std::fs::read(&b).unwrap(),
            "the same seed, the same file"
        );
        let model = Model::new(WeightsFile::open(&a).unwrap()).unwrap();
        let tok = Tokenizer::from_json(model.weights().tokenizer().unwrap()).unwrap();
        let ids = tok.encode("the cat sat on the mat");
        assert_eq!(tok.decode(&ids, false), "the cat sat on the mat");
        let out = model.generate_greedy(&ids, 10).unwrap();
        assert!(!out.is_empty() && out.iter().all(|&t| (t as usize) < model.config.vocab));
        assert_eq!(model.embed(&ids).unwrap().len(), 32);
        drop(model);
        let _ = std::fs::remove_file(&a);
        let _ = std::fs::remove_file(&b);
    }
}
