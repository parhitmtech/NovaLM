//! NovaLM against Hugging Face transformers on SmolLM2-135M (tests/fixtures/smollm2-135m.json, made by
//! scripts/reference.py): the same token ids for every string; for every prompt, the same most likely next token at
//! every position, the same 20 largest logits at the last one, and the same greedy continuation.
//!
//! Needs the model: NOVALM_MODEL=path/to/smollm2-135m.nvw cargo test --release (novalm fetch and convert make it).
//! Without it the tests say so and pass.

use novalm::json::Json;
use novalm::model::argmax;
use novalm::{KvCache, Model, Tokenizer, WeightsFile};

fn fixture() -> Json {
    let text =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/smollm2-135m.json")).unwrap();
    Json::parse(&text).unwrap()
}

fn ids(v: &Json) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn model() -> Option<Model> {
    let Ok(path) = std::env::var("NOVALM_MODEL") else {
        eprintln!("NOVALM_MODEL is not set: the SmolLM2-135M comparisons are skipped");
        return None;
    };
    Some(Model::new(WeightsFile::open(path).unwrap()).unwrap())
}

#[test]
fn tokenizer_matches_transformers() {
    let Some(model) = model() else { return };
    let tokenizer = Tokenizer::from_json(model.weights().tokenizer().unwrap()).unwrap();
    let f = fixture();
    for s in f.get("strings").unwrap().as_array().unwrap() {
        let text = s.get("text").unwrap().as_str().unwrap();
        let want = ids(s.get("ids").unwrap());
        assert_eq!(tokenizer.encode(text), want, "{text:?}");
        assert_eq!(tokenizer.decode(&want, true), text, "{text:?} decoded");
    }
}

#[test]
fn logits_and_greedy_tokens_match_transformers() {
    let Some(model) = model() else { return };
    let f = fixture();
    let mut largest = 0.0f32;
    for p in f.get("prompts").unwrap().as_array().unwrap() {
        let text = p.get("text").unwrap().as_str().unwrap();
        let prompt = ids(p.get("ids").unwrap());
        let mut cache = KvCache::new(&model.config, prompt.len());
        let logits = model.prefill(&prompt, &mut cache);

        let argmaxes: Vec<u32> = logits.iter().map(|l| argmax(l) as u32).collect();
        assert_eq!(
            argmaxes,
            ids(p.get("argmax").unwrap()),
            "{text:?}: the next token at each position"
        );

        let last = logits.last().unwrap();
        let top_ids = ids(p.get("top_ids").unwrap());
        let top_logits = p.get("top_logits").unwrap().as_array().unwrap();
        for (&id, want) in top_ids.iter().zip(top_logits) {
            let diff = (last[id as usize] - want.as_f64().unwrap() as f32).abs();
            largest = largest.max(diff);
            assert!(diff < 2e-3, "{text:?}: token {id}'s logit differs by {diff}");
        }

        let greedy = model.generate_greedy(&prompt, 24);
        assert_eq!(
            greedy,
            ids(p.get("greedy").unwrap()),
            "{text:?}: the greedy continuation"
        );
    }
    eprintln!("largest logit difference from transformers: {largest:.2e}");
}
