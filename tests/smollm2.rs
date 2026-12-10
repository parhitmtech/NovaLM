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
        let logits = model.prefill(&prompt, &mut cache).unwrap();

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

        let greedy = model.generate_greedy(&prompt, 24).unwrap();
        assert_eq!(
            greedy,
            ids(p.get("greedy").unwrap()),
            "{text:?}: the greedy continuation"
        );
    }
    eprintln!("largest logit difference from transformers: {largest:.2e}");
}

// The paged cache gives the contiguous cache's logits, bit for bit: the same keys and values, read through a block
// table
#[test]
fn paged_cache_is_the_contiguous_cache() {
    use novalm::{BlockPool, KvStore};
    let Some(model) = model() else { return };
    let f = fixture();
    let prompt = ids(f.get("prompts").unwrap().as_array().unwrap()[2].get("ids").unwrap());
    let mut flat = KvCache::new(&model.config, 64);
    let mut pool = BlockPool::new(&model.config, 16, 4); // small blocks: the 9-token prompt spans three
    let seq = pool.new_sequence();
    let mut tokens = prompt.clone();
    for i in 0..40 {
        let a = model.forward(tokens[i], &mut flat).unwrap();
        let b = model.forward(tokens[i], &mut pool.view(seq)).unwrap();
        assert!(
            a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "position {i}"
        );
        if i + 1 == tokens.len() {
            tokens.push(argmax(&a) as u32);
        }
    }
    assert_eq!(pool.table(seq).len(), 10, "40 tokens in blocks of 4");
    assert!(pool.view(seq).begin_token().is_ok());
}

// Forked from one prompt, each sequence continues as if it had run alone: its logits are those of a contiguous cache
// fed the prompt and its own tokens. The prompt's blocks are held once.
#[test]
fn forked_sequences_share_the_prompt() {
    use novalm::BlockPool;
    let Some(model) = model() else { return };
    let f = fixture();
    let prompt = ids(f.get("prompts").unwrap().as_array().unwrap()[0].get("ids").unwrap()); // 5 tokens
    let mut pool = BlockPool::new(&model.config, 32, 4);
    let root = pool.new_sequence();
    let last = model.prefill(&prompt, &mut pool.view(root)).unwrap().pop().unwrap();
    let prompt_blocks = pool.stats().blocks_in_use;

    // three continuations: the three most likely first tokens, then greedy
    let mut order: Vec<usize> = (0..last.len()).collect();
    order.sort_by(|&a, &b| last[b].total_cmp(&last[a]));
    // forked, then the root ended: the three hold the prompt's blocks
    let seqs: Vec<_> = (0..3).map(|_| pool.fork(root)).collect();
    pool.free_sequence(root);

    let mut runs = Vec::new();
    for (&first, &seq) in order[..3].iter().zip(&seqs) {
        let mut tokens = vec![first as u32];
        let mut logits = Vec::new();
        for _ in 0..12 {
            let l = model.forward(*tokens.last().unwrap(), &mut pool.view(seq)).unwrap();
            tokens.push(argmax(&l) as u32);
            logits.push(l);
        }
        runs.push((tokens, logits));
    }

    let stats = pool.stats();
    assert_eq!(
        stats.copies, 2,
        "the shared partial block is copied by the first two to write; the third owns it"
    );

    for (tokens, logits) in &runs {
        let mut flat = KvCache::new(&model.config, 32);
        model.prefill(&prompt, &mut flat).unwrap();
        let mut want = Vec::new();
        for &t in &tokens[..12] {
            want.push(model.forward(t, &mut flat).unwrap());
        }
        for (a, b) in want.iter().zip(logits) {
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }
    // 17 tokens each: 5 blocks of 4, the first one shared by all three
    assert_eq!(stats.blocks_in_use, prompt_blocks - 1 + 3 * 4);
}

// Served within a budget too small for all at once, preempting and recomputing: each request's tokens are its
// greedy tokens alone
#[test]
fn a_budget_preempts_and_recomputes_without_changing_tokens() {
    use novalm::{Engine, Plan, Policy, Request};
    let Some(model) = model() else { return };
    let f = fixture();
    let prompts: Vec<Vec<u32>> = f
        .get("prompts")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|p| ids(p.get("ids").unwrap()))
        .collect();
    let plan = Plan {
        blocks: 4, // 16 tokens of blocks of 4: one request at a time when they grow
        ..Plan::new(&model.config, model.weights().tensor_bytes(), 1 << 30, 4, 64).unwrap()
    };
    let mut engine = Engine::new(&model, &model.config, plan, Policy::Preempt);
    for p in &prompts {
        engine
            .submit(Request {
                prompt: p.clone(),
                max_tokens: 6,
            })
            .unwrap();
    }
    let report = engine.run().unwrap();
    assert!(report.preemptions > 0 && report.peak_blocks <= 4);
    for (p, out) in prompts.iter().zip(&report.outputs) {
        assert_eq!(*out, model.generate_greedy(p, 6).unwrap());
    }
}
