//! novalm: models as Nova's weights files.
//!
//!   novalm fetch HuggingFaceTB/SmolLM2-135M models/SmolLM2-135M     download a model's files from the Hugging Face Hub
//!   novalm convert models/SmolLM2-135M smollm2-135m.nvw [--f32]     safetensors, config and tokenizer to one .nvw file
//!   novalm info smollm2-135m.nvw                                    what the file holds, and how long opening it took
//!   novalm verify smollm2-135m.nvw [models/SmolLM2-135M]            checksums; and every tensor against the safetensors
//!   novalm generate smollm2-135m.nvw "Once upon a time" [--tokens 64]   greedy text, and how fast
//!   novalm kv-bench smollm2-135m.nvw                                 the paged KV cache against the contiguous one
//!   novalm plan smollm2-135m.nvw 512MiB                              what a memory budget holds: blocks, tokens, sequences
//!   novalm serve-bench smollm2-135m.nvw 300MiB                       serving within a budget: reserving, or preempting
//!   novalm rollout-bench smollm2-135m.nvw                            RL rollouts and scoring: shared prompts, a prefix cache
//!   novalm dump smollm2-135m.nvw DIR                                every tensor as DIR/<name>.npy (f32), and config.json
//!   novalm logits smollm2-135m.nvw 5 17 9                            the logits after each token, one line each
//!   novalm gpu-check smollm2-135m.nvw KERNELS [--tokens N]         the forward pass on a GPU (Nova's kernels, compiled
//!                                                                    by Triton into KERNELS) against the CPU's, and how fast
//!   novalm tiny tiny.nvw [seed [--bf16]]                             a tiny random model, for tests (bf16: stored so)
//!
//! fetch uses curl (NovaLM has no dependencies, so no TLS of its own); a gated model needs HF_TOKEN set.

use novalm::json::Json;
use novalm::model::argmax;
use novalm::rollout::{self, log_softmax};
use novalm::safetensors::SafeTensors;
use novalm::weights::{self, Dtype, WeightsFile};
use novalm::{BlockPool, Engine, KvCache, Model, Plan, Policy, PrefixCache, Sampling, SeqId, Tokenizer};
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const FILES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["fetch", repo, dir] => fetch(repo, Path::new(dir)),
        ["convert", dir, out] => convert(Path::new(dir), Path::new(out), false),
        ["convert", dir, out, "--f32"] => convert(Path::new(dir), Path::new(out), true),
        ["info", file] => info(Path::new(file)),
        ["verify", file] => verify(Path::new(file), None),
        ["verify", file, dir] => verify(Path::new(file), Some(Path::new(dir))),
        ["kv-bench", file] => kv_bench(Path::new(file)),
        ["plan", file, budget] => plan(Path::new(file), budget),
        ["serve-bench", file, budget] => serve_bench(Path::new(file), budget),
        ["rollout-bench", file] => rollout_bench(Path::new(file)),
        ["tiny", out] => novalm::tiny::write(Path::new(out), 1).map_err(Into::into),
        ["tiny", out, seed, "--bf16"] => seed.parse().map_err(Into::into).and_then(|s| novalm::tiny::write_as(Path::new(out), s, true).map_err(Into::into)),
        ["tiny", out, seed] => seed.parse().map_err(Into::into).and_then(|s| novalm::tiny::write(Path::new(out), s).map_err(Into::into)),
        ["dump", file, dir] => dump(Path::new(file), Path::new(dir)),
        ["gpu-serve", file, kernels] => gpu_serve(Path::new(file), Path::new(kernels), 32),
        ["gpu-serve", file, kernels, "--requests", n] => n.parse().map_err(Into::into).and_then(|n| gpu_serve(Path::new(file), Path::new(kernels), n)),
        ["gpu-tp", file, kernels] => gpu_tp(Path::new(file), Path::new(kernels), 3, 64),
        ["gpu-tp", file, kernels, "--ranks", r] => r.parse().map_err(Into::into).and_then(|r| gpu_tp(Path::new(file), Path::new(kernels), r, 64)),
        ["gpu-tp", file, kernels, "--ranks", r, "--tokens", n] => r.parse::<usize>().map_err(Into::into).and_then(|r| n.parse().map_err(Into::into).map(|n| (r, n))).and_then(|(r, n)| gpu_tp(Path::new(file), Path::new(kernels), r, n)),
        ["gpu-check", file, kernels] => gpu_check(Path::new(file), Path::new(kernels), 64),
        ["gpu-check", file, kernels, "--tokens", n] => n.parse().map_err(Into::into).and_then(|n| gpu_check(Path::new(file), Path::new(kernels), n)),
        ["logits", file, tokens @ ..] if !tokens.is_empty() => logits(Path::new(file), tokens),
        ["generate", file, prompt] => generate(Path::new(file), prompt, 64),
        ["generate", file, prompt, "--tokens", n] => n.parse().map_err(Into::into).and_then(|n| generate(Path::new(file), prompt, n)),
        _ => Err(
            "usage: novalm fetch REPO DIR | convert DIR OUT.nvw [--f32] | info FILE.nvw | verify FILE.nvw [DIR] | generate FILE.nvw PROMPT [--tokens N] | kv-bench FILE.nvw | plan FILE.nvw BUDGET | serve-bench FILE.nvw BUDGET | rollout-bench FILE.nvw | dump FILE.nvw DIR | gpu-check FILE.nvw KERNELS [--tokens N] | gpu-serve FILE.nvw BATCH_KERNELS [--requests N] | gpu-tp FILE.nvw TP_KERNELS [--ranks N [--tokens N]] | logits FILE.nvw TOKEN... | tiny OUT.nvw [SEED [--bf16]]".into(),
        ),
    };
    if let Err(e) = result {
        eprintln!("novalm: {e}");
        std::process::exit(1);
    }
}

fn fetch(repo: &str, dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    for f in FILES {
        let url = format!("https://huggingface.co/{repo}/resolve/main/{f}");
        let out = dir.join(f);
        let mut curl = Command::new("curl");
        curl.args(["-sSfL", "--retry", "3", "-o"]).arg(&out).arg(&url);
        if let Ok(token) = std::env::var("HF_TOKEN") {
            curl.arg("-H").arg(format!("Authorization: Bearer {token}"));
        }
        let status = curl.status().map_err(|e| format!("curl: {e} (is curl installed?)"))?;
        if !status.success() {
            return Err(format!("could not download {url}").into());
        }
        println!("{} ({} bytes)", out.display(), std::fs::metadata(&out)?.len());
    }
    Ok(())
}

fn convert(dir: &Path, out: &Path, to_f32: bool) -> Result<()> {
    let t0 = Instant::now();
    let model = SafeTensors::open(dir.join("model.safetensors"))?;
    let config = std::fs::read(dir.join("config.json"))?;
    let tokenizer = std::fs::read(dir.join("tokenizer.json"))?;
    weights::convert(&model, &config, &tokenizer, out, to_f32)?;
    println!(
        "{}: {} tensors, {:.1} MiB, in {:.2} s",
        out.display(),
        model.tensors.len(),
        std::fs::metadata(out)?.len() as f64 / 1048576.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn info(file: &Path) -> Result<()> {
    let t0 = Instant::now();
    let w = WeightsFile::open(file)?;
    let opened = t0.elapsed().as_secs_f64();
    let config = Json::parse(w.config()?)?;
    let field = |k: &str| config.get(k).map(|v| format!("{v:?}")).unwrap_or_else(|| "-".into());
    let tensors: Vec<_> = w.entries().iter().filter(|e| e.dtype != Dtype::U8).collect();
    let params: usize = tensors.iter().map(|e| e.shape.iter().product::<usize>()).sum();
    let mut dtypes: Vec<String> = tensors.iter().map(|e| format!("{:?}", e.dtype)).collect();
    dtypes.dedup();
    println!("{}: opened (mapped) in {:.2} ms", file.display(), opened * 1000.0);
    println!(
        "  {} tensors, {} parameters, {:.1} MiB of weights ({})",
        tensors.len(),
        params,
        w.tensor_bytes() as f64 / 1048576.0,
        dtypes.join(", ")
    );
    for k in [
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
    ] {
        println!("  {k}: {}", field(k));
    }
    println!("  tokenizer: {} bytes", w.tokenizer()?.len());
    Ok(())
}

fn verify(file: &Path, dir: Option<&Path>) -> Result<()> {
    let w = WeightsFile::open(file)?;
    let t0 = Instant::now();
    w.verify()?;
    println!(
        "checksums: every section matches ({:.0} ms)",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    let Some(dir) = dir else { return Ok(()) };
    // Every tensor, value by value, against the safetensors it came from: bytes when the dtype is kept, values when
    // converted to f32 (bf16 and f16 convert exactly)
    let model = SafeTensors::open(dir.join("model.safetensors"))?;
    let mut checked = 0;
    for t in &model.tensors {
        let mine = w.tensor(&t.name).ok_or_else(|| format!("'{}' is missing", t.name))?;
        if mine.shape != t.shape.as_slice() {
            return Err(format!("'{}': shape {:?}, not {:?}", t.name, mine.shape, t.shape).into());
        }
        let same = if mine.dtype == t.dtype {
            mine.bytes == model.data(t)
        } else {
            let theirs = novalm::TensorRef {
                name: &t.name,
                dtype: t.dtype,
                shape: &t.shape,
                bytes: model.data(t),
            };
            (0..mine.len()).all(|i| mine.get(i).to_bits() == theirs.get(i).to_bits())
        };
        if !same {
            return Err(format!("'{}' differs from the safetensors", t.name).into());
        }
        checked += 1;
    }
    if w.config()?.as_bytes() != std::fs::read(dir.join("config.json"))?
        || w.tokenizer()?.as_bytes() != std::fs::read(dir.join("tokenizer.json"))?
    {
        return Err("the configuration or tokenizer differs".into());
    }
    println!(
        "all {checked} tensors, the configuration and the tokenizer are the same as in {}",
        dir.display()
    );
    Ok(())
}

fn generate(file: &Path, prompt: &str, tokens: usize) -> Result<()> {
    let t0 = Instant::now();
    let model = Model::new(WeightsFile::open(file)?)?;
    let tokenizer = Tokenizer::from_json(model.weights().tokenizer()?)?;
    let loaded = t0.elapsed().as_secs_f64();
    let ids = tokenizer.encode(prompt);
    if ids.is_empty() {
        return Err("the prompt has no tokens".into());
    }
    let mut cache = KvCache::new(&model.config, ids.len() + tokens);
    let t0 = Instant::now();
    let mut logits = model.prefill(&ids, &mut cache)?.pop().unwrap();
    let prefill = t0.elapsed().as_secs_f64();
    print!("{prompt}");
    let t0 = Instant::now();
    let mut out = Vec::new();
    for _ in 0..tokens {
        let next = argmax(&logits) as u32;
        if Some(next) == model.config.eos {
            break;
        }
        // print what the tokens so far decode to, beyond what was printed: a character may span tokens
        let before = tokenizer.decode(&out, false);
        out.push(next);
        let after = tokenizer.decode(&out, false);
        print!("{}", after.strip_prefix(&before).unwrap_or(""));
        std::io::stdout().flush()?;
        logits = model.forward(next, &mut cache)?;
    }
    let decode = t0.elapsed().as_secs_f64();
    eprintln!(
        "\n\n[loaded in {:.0} ms; {} prompt tokens in {:.2} s; {} tokens at {:.1} tokens/s; KV cache {:.1} MiB for {} tokens]",
        loaded * 1000.0,
        ids.len(),
        prefill,
        out.len(),
        out.len() as f64 / decode,
        cache.bytes() as f64 / 1048576.0,
        cache.capacity
    );
    Ok(())
}

// A story to cut prompts from: any text works, this one tokenizes to a few hundred tokens
const STORY: &str = "The lighthouse keeper had lived on the island for thirty years. Every evening she climbed the one \
hundred and twelve steps to the lamp, trimmed the wick, wound the clockwork that turned the lens, and wrote the \
weather in a book that nobody read. Ships passed in the night and never knew her name. One autumn a storm came that \
was worse than any she remembered: the wind tore slates from the roof, the sea climbed the rocks, and the lamp \
flickered as the glass shook in its frame. Far out, a small fishing boat was turning in circles, its engine dead, its \
crew waving a torch. She could not reach them, but she could keep the light burning, so she sat beside it all night, \
feeding it oil and wiping the salt from the glass, until the grey morning showed the boat safe in the lee of the \
island. The crew came ashore at noon with bread, cheese and a bottle of wine, and for the first time in thirty years \
someone read the weather book. ";

struct Request {
    prompt: Vec<u32>,
    out: usize,
}

// Runs requests together, one token for every unfinished one per step, as a server batches them: each through a
// cache made by store_for; the tokens each produced
fn serve<S: KvStoreHandle>(model: &Model, requests: &[Request], store: &mut S) -> Result<Vec<Vec<u32>>> {
    let n = requests.len();
    let mut out: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut next: Vec<u32> = vec![0; n];
    for (i, r) in requests.iter().enumerate() {
        let logits = store.with(i, |c| model.prefill(&r.prompt, c))?.pop().unwrap();
        next[i] = argmax(&logits) as u32;
    }
    loop {
        let mut active = false;
        for (i, r) in requests.iter().enumerate() {
            if out[i].len() == r.out {
                continue;
            }
            active = true;
            out[i].push(next[i]);
            if out[i].len() < r.out {
                let logits = store.with(i, |c| model.forward(next[i], c))?;
                next[i] = argmax(&logits) as u32;
            }
        }
        if !active {
            return Ok(out);
        }
    }
}

// A cache for each request: contiguous ones, or sequences of one pool
trait KvStoreHandle {
    fn with<T>(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut dyn novalm::KvStore) -> std::result::Result<T, novalm::Error>,
    ) -> Result<T>;
}

impl KvStoreHandle for Vec<KvCache> {
    fn with<T>(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut dyn novalm::KvStore) -> std::result::Result<T, novalm::Error>,
    ) -> Result<T> {
        Ok(f(&mut self[i])?)
    }
}

impl KvStoreHandle for (BlockPool, Vec<SeqId>) {
    fn with<T>(
        &mut self,
        i: usize,
        f: impl FnOnce(&mut dyn novalm::KvStore) -> std::result::Result<T, novalm::Error>,
    ) -> Result<T> {
        let id = self.1[i];
        Ok(f(&mut self.0.view(id))?)
    }
}

// The training side of RL (L6), as a GRPO-style loop runs it: each step, a group of samples for each prompt (the
// prompts share a system prompt), then every sample scored by the policy and by a frozen reference model, then an
// update. Against the same work done plainly: each sample fed with its prompt from scratch, for sampling and for each
// score. The update is not made (NovaLM does not train): the policy's prefix cache is invalidated as an update would.
fn rollout_bench(file: &Path) -> Result<()> {
    let policy = Model::new(WeightsFile::open(file)?)?;
    let reference = Model::new(WeightsFile::open(file)?)?; // frozen: the same weights, its own cache
    let tokenizer = Tokenizer::from_json(policy.weights().tokenizer()?)?;
    let c = &policy.config;
    let system = tokenizer.encode(&STORY[..300]);
    let questions = [
        "Who kept the light?",
        "How long had she lived there?",
        "What did she climb?",
        "Why?",
    ];
    let prompts: Vec<Vec<u32>> = questions
        .iter()
        .map(|q| [system.clone(), tokenizer.encode(&format!(" Question: {q} Answer:"))].concat())
        .collect();
    let (steps, n, max_tokens) = (2, 4, 16);
    const BLOCK: usize = 16;
    println!(
        "{}: {steps} steps x {} prompts (a {}-token system prompt, then a question; {}-{} tokens) x {n} samples of up to {max_tokens} tokens; each sample scored by the policy and by a reference model",
        file.display(),
        prompts.len(),
        system.len(),
        prompts.iter().map(Vec::len).min().unwrap(),
        prompts.iter().map(Vec::len).max().unwrap()
    );

    // Shared: one pool per model, a prefix cache each
    let t0 = Instant::now();
    let (mut ppool, mut rpool) = (BlockPool::new(c, 256, BLOCK), BlockPool::new(c, 256, BLOCK));
    let (mut pcache, mut rcache) = (PrefixCache::new(), PrefixCache::new());
    let mut fed = 0; // the samples' own tokens; the prompts' are the caches' count
    let mut all = Vec::new();
    for step in 0..steps {
        // The system prompt cached by itself, so every question after it feeds only its own tokens
        pcache.prompt(&policy, &mut ppool, &system)?;
        rcache.prompt(&reference, &mut rpool, &system)?;
        for (i, prompt) in prompts.iter().enumerate() {
            let sampling = Sampling {
                temperature: 0.8,
                seed: (step * 100 + i) as u64,
            };
            let group = rollout::rollout(&policy, &mut ppool, &mut pcache, prompt, n, max_tokens, sampling)?;
            fed += group.fed - group.prompt_fed;
            let tokens: Vec<Vec<u32>> = group.samples.iter().map(|s| s.tokens.clone()).collect();
            let before = (pcache.misses, pcache.partial);
            let scored = rollout::score(&policy, &mut ppool, &mut pcache, prompt, &tokens)?;
            assert_eq!(
                (pcache.misses, pcache.partial),
                before,
                "the prompt was cached by its rollout"
            );
            let reference_scored = rollout::score(&reference, &mut rpool, &mut rcache, prompt, &tokens)?;
            for ((s, a), b) in group.samples.iter().zip(&scored).zip(&reference_scored) {
                if &s.logprobs != a || &s.logprobs != b {
                    return Err("the sampler's log-probabilities differ from the trainer's".into());
                }
            }
            fed += tokens.iter().map(|t| 2 * (t.len() - 1)).sum::<usize>();
            all.push(tokens);
        }
        pcache.invalidate(&mut ppool); // the update: the policy's keys and values are stale
    }
    fed += pcache.fed + rcache.fed;
    let shared_secs = t0.elapsed().as_secs_f64();
    let shared_peak = (ppool.stats().peak_blocks_in_use + rpool.stats().peak_blocks_in_use) * ppool.block_bytes();

    // Plain: every sample fed with its prompt, three times (sampled, scored by each model)
    let t0 = Instant::now();
    let mut plain_fed = 0;
    let mut plain_peak = 0;
    for (k, tokens) in all.iter().enumerate() {
        let prompt = &prompts[k % prompts.len()];
        let mut group_bytes = 0;
        for t in tokens {
            for model in [&policy, &policy, &reference] {
                let mut cache = KvCache::new(c, prompt.len() + t.len());
                let mut logits = model.prefill(prompt, &mut cache)?.pop().unwrap();
                let mut lp = 0.0;
                for (j, &tok) in t.iter().enumerate() {
                    lp += log_softmax(&logits)[tok as usize];
                    if j + 1 < t.len() {
                        logits = model.forward(tok, &mut cache)?;
                    }
                }
                std::hint::black_box(lp);
                plain_fed += prompt.len() + t.len() - 1;
                group_bytes = group_bytes.max(cache.bytes());
            }
        }
        plain_peak = plain_peak.max(group_bytes * tokens.len() * 2); // a group's samples at once, in two models
    }
    let plain_secs = t0.elapsed().as_secs_f64();

    println!(
        "   plain:  {plain_fed:>6} tokens fed, {plain_secs:>6.1} s, {:>6.1} MiB of keys and values for a group in both models",
        mib(plain_peak)
    );
    println!(
        "   shared: {fed:>6} tokens fed, {shared_secs:>6.1} s, {:>6.1} MiB at the peak (both pools); {:.1}x fewer tokens, {:.1}x faster",
        mib(shared_peak),
        plain_fed as f64 / fed as f64,
        plain_secs / shared_secs
    );
    println!(
        "   prefix caches: policy {} fed whole, {} from the system prompt, {} found (invalidated each step); reference {} whole, {} from the system prompt, {} found",
        pcache.misses, pcache.partial, pcache.hits, rcache.misses, rcache.partial, rcache.hits
    );
    println!("   the sampler's log-probabilities equal both scorers' exactly");
    Ok(())
}

// Every tensor of a weights file as a NumPy .npy file of f32 (bf16 widened as inference reads it), and the
// config.json: for checking another implementation of the forward pass against this one (NovaComp's GPU kernels,
// run on the CPU by compiler/kernels/nova/llama_check.py)
fn dump(file: &Path, dir: &Path) -> Result<()> {
    let w = WeightsFile::open(file)?;
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), w.config()?)?;
    let mut n = 0;
    for e in w.entries() {
        if e.dtype == Dtype::U8 {
            continue; // the configuration and the tokenizer
        }
        let t = w.tensor(&e.name).unwrap();
        let shape: Vec<String> = e.shape.iter().map(|d| d.to_string()).collect();
        let shape = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            format!("({})", shape.join(", "))
        };
        let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        bytes.extend_from_slice(&(header.len() as u16).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for i in 0..t.len() {
            bytes.extend_from_slice(&t.get(i).to_le_bytes());
        }
        std::fs::write(dir.join(format!("{}.npy", e.name)), bytes)?;
        n += 1;
    }
    println!("{n} tensors and config.json in {}", dir.display());
    Ok(())
}

// The GPU's forward pass against the CPU's: a prompt, then n tokens generated greedily on each, every step's logits
// compared (the largest difference relative to the largest logit) and the tokens; and each one's tokens per second
#[cfg(target_os = "linux")]
fn gpu_check(file: &Path, kernels: &Path, n: usize) -> Result<()> {
    let model = Model::new(WeightsFile::open(file)?)?;
    let tokenizer = Tokenizer::from_json(model.weights().tokenizer()?)?;
    let prompt = tokenizer.encode("The lighthouse keeper climbed the stairs every evening, and");
    // f32 matrices; then, for a model stored in bf16, bf16 matrices too (the same values, half the bytes)
    let stored_bf16 = model
        .weights()
        .entries()
        .iter()
        .any(|e| e.name == "model.embed_tokens.weight" && e.dtype == Dtype::BF16);
    gpu_check_one(&model, &tokenizer, &prompt, file, kernels, n, false)?;
    if stored_bf16 {
        gpu_check_one(&model, &tokenizer, &prompt, file, kernels, n, true)?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn gpu_check_one(
    model: &Model,
    tokenizer: &Tokenizer,
    prompt: &[u32],
    file: &Path,
    kernels: &Path,
    n: usize,
    bf16: bool,
) -> Result<()> {
    let t0 = Instant::now();
    let mut gpu = novalm::gpu::GpuModel::new(model, kernels, prompt.len() + n, bf16)?;
    println!(
        "{}, {} matrices: weights on the GPU in {:.2} s",
        file.display(),
        if bf16 { "bf16" } else { "f32" },
        t0.elapsed().as_secs_f64()
    );

    let mut cpu_cache = KvCache::new(&model.config, prompt.len() + n);
    let (mut worst, mut same, mut steps) = (0.0f32, 0, 0);
    let mut cpu_secs = 0.0;
    let mut cpu_tokens = Vec::new();
    let mut token = prompt[0];
    for i in 0..prompt.len() + n - 1 {
        let t = Instant::now();
        let c = model.forward(token, &mut cpu_cache)?;
        cpu_secs += t.elapsed().as_secs_f64();
        let g = gpu.forward(token)?;
        let top = c.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let diff = c.iter().zip(&g).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        worst = worst.max(diff / top);
        steps += 1;
        // The device's own argmax as well as the logits'
        same += usize::from(argmax(&c) == argmax(&g) && argmax(&c) as u32 == gpu.next()?);
        // Both continue from the CPU's choice, so one differing argmax does not change every later step
        token = if i + 1 < prompt.len() {
            prompt[i + 1]
        } else {
            argmax(&c) as u32
        };
        if i + 1 >= prompt.len() {
            cpu_tokens.push(token);
        }
    }
    println!(
        "{steps} steps: logits within {worst:.2e} of the CPU's (relative), the same next token at {same} of {steps}"
    );
    println!("generated: {:?}", tokenizer.decode(&cpu_tokens, false));

    // Then generation as it runs: the prompt fed, then each token chosen on the device and only it read back; with
    // every launch made each step, then with a step captured once as a CUDA graph and replayed
    let gpu_steps = prompt.len() + n - 1;
    let generate = |gpu: &mut novalm::gpu::GpuModel| -> Result<(Vec<u32>, f64, usize)> {
        gpu.reset()?;
        let launches = gpu.gpu.launches;
        let t = Instant::now();
        for &p in prompt {
            gpu.step(Some(p))?;
        }
        let mut tokens = vec![gpu.next()?];
        while tokens.len() < n {
            gpu.step(None)?;
            tokens.push(gpu.next()?);
        }
        Ok((
            tokens,
            gpu_steps as f64 / t.elapsed().as_secs_f64(),
            (gpu.gpu.launches - launches) / gpu_steps,
        ))
    };
    let (plain, plain_rate, plain_launches) = generate(&mut gpu)?;
    gpu.capture()?;
    let (graphed, graph_rate, graph_launches) = generate(&mut gpu)?;
    let verdict = |t: &Vec<u32>| {
        if *t == cpu_tokens {
            "the CPU's tokens"
        } else {
            "DIFFERENT tokens"
        }
    };
    println!(
        "generated on the GPU alone, each token read back as it is chosen: {} (launches), {} (CUDA graph)",
        verdict(&plain),
        verdict(&graphed)
    );
    println!(
        "CPU {:.1} tokens/s; GPU {:.1} tokens/s ({plain_launches} launches a token), {:.1} tokens/s with a CUDA graph \
         ({graph_launches} launch a token)",
        steps as f64 / cpu_secs,
        plain_rate,
        graph_rate
    );
    if same != steps || worst > 1e-3 || plain != cpu_tokens || graphed != cpu_tokens {
        return Err("the GPU's forward pass differs from the CPU's".into());
    }
    Ok(())
}

// N requests of different lengths, from one text: request i's prompt a stretch of it, and its own number to generate
#[cfg(target_os = "linux")]
fn serve_requests(tokenizer: &Tokenizer, n: usize) -> Vec<novalm::gpu_batch::Request> {
    let text = tokenizer.encode(
        "The lighthouse keeper climbed the stairs every evening, and from the top he watched the ships come in \
         across the bay. Some nights the fog rolled over the water so thick that he could not see the rocks below, \
         and he kept the lamp burning until morning. The harbor master said he had never lost a ship.",
    );
    (0..n)
        .map(|i| {
            let start = (i * 3) % 20;
            let len = 4 + (i * 7) % 24;
            novalm::gpu_batch::Request {
                prompt: text[start..(start + len).min(text.len())].to_vec(),
                max_tokens: 16 + (i * 13) % 48,
            }
        })
        .collect()
}

// Greedy decoding on the CPU, exactly max_tokens (gpu_batch::serve does not stop at an end token)
#[cfg(target_os = "linux")]
fn cpu_greedy(model: &Model, prompt: &[u32], n: usize) -> Result<Vec<u32>> {
    let mut cache = KvCache::new(&model.config, prompt.len() + n);
    let mut logits = Vec::new();
    for &t in prompt {
        logits = model.forward(t, &mut cache)?;
    }
    let mut out = Vec::new();
    for _ in 0..n {
        let next = argmax(&logits) as u32;
        out.push(next);
        logits = model.forward(next, &mut cache)?;
    }
    Ok(out)
}

/// L8: requests served in batches on the GPU (llama_batch.nova's kernels): each request's tokens against its
/// tokens decoded alone on the CPU, every output's logits too at a batch of 8, then throughput and time to the first
/// token at batch sizes 1 to 32, each with prompts fed whole (prefill) and one token a step
#[cfg(target_os = "linux")]
fn gpu_serve(file: &Path, kernels: &Path, n: usize) -> Result<()> {
    use novalm::gpu_batch::{GpuBatch, Served, serve};
    let model = Model::new(WeightsFile::open(file)?)?;
    let tokenizer = Tokenizer::from_json(model.weights().tokenizer()?)?;
    let requests = serve_requests(&tokenizer, n);
    let capacity = requests
        .iter()
        .map(|r| r.prompt.len() + r.max_tokens)
        .max()
        .unwrap_or(1);
    let max_batch = 32usize.min(n.max(1));
    let max_rows = 256;
    let blocks = max_batch * capacity.div_ceil(novalm::gpu_batch::BLOCK_TOKENS);
    let mut gpu = GpuBatch::new(&model, kernels, max_batch, max_rows, capacity, blocks)?;
    // Each request decoded alone on the CPU: the tokens every batched run must give
    let reference: Vec<Vec<u32>> = requests
        .iter()
        .map(|r| cpu_greedy(&model, &r.prompt, r.max_tokens))
        .collect::<Result<_>>()?;
    let generated: usize = requests.iter().map(|r| r.max_tokens).sum();
    println!(
        "{}: {n} requests (prompts of {} to {} tokens, {} to {} to generate, {generated} in all); {blocks} blocks of {} \
         positions, up to {max_batch} sequences and {max_rows} rows a step",
        file.display(),
        requests.iter().map(|r| r.prompt.len()).min().unwrap_or(0),
        requests.iter().map(|r| r.prompt.len()).max().unwrap_or(0),
        requests.iter().map(|r| r.max_tokens).min().unwrap_or(0),
        requests.iter().map(|r| r.max_tokens).max().unwrap_or(0),
        novalm::gpu_batch::BLOCK_TOKENS
    );

    // Every output's logits at a batch of 8, prompts whole: each request's CPU forward pass fed up to the output's
    // position on its own cache, then compared
    gpu.admit = 8.min(max_batch);
    let mut caches: Vec<KvCache> = requests
        .iter()
        .map(|r| KvCache::new(&model.config, r.prompt.len() + r.max_tokens))
        .collect();
    let mut cpu_fed = vec![0usize; n];
    let mut worst = 0.0f32;
    let mut check = |g: &GpuBatch, request: usize, pos: usize, o: usize| -> std::result::Result<(), novalm::Error> {
        let r = &requests[request];
        let mut cpu = Vec::new();
        while cpu_fed[request] <= pos {
            let q = cpu_fed[request];
            let token = if q < r.prompt.len() {
                r.prompt[q]
            } else {
                reference[request][q - r.prompt.len()]
            };
            cpu = model.forward(token, &mut caches[request])?;
            cpu_fed[request] += 1;
        }
        let got = g.logits(o)?;
        let top = cpu.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let diff = cpu.iter().zip(&got).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        worst = worst.max(diff / top);
        Ok(())
    };
    let checked = serve(&mut gpu, &requests, Some(&mut check))?;
    let same = checked.outputs.iter().zip(&reference).filter(|(a, b)| a == b).count();
    println!(
        "batch of 8, prompts whole, every output checked: logits within {worst:.2e} of the CPU's (relative), {same} \
         of {n} requests the CPU's tokens, {} steps",
        checked.steps
    );
    let mut ok = same == n && worst <= 1e-3;

    // Throughput and time to the first token: the same requests at each batch size, prompts whole and one token a
    // step, each a warm-up run (capturing its CUDA graphs) then a timed one
    let mean_ms = |r: &Served| 1e3 * r.first_token.iter().sum::<f64>() / r.first_token.len().max(1) as f64;
    println!("            prompts whole (prefill)                  prompts one token a step");
    println!("batch  steps  tokens/s  generated/s  first token     steps  tokens/s  generated/s  first token");
    for b in [1usize, 2, 4, 8, 16, 32] {
        if b > max_batch {
            break;
        }
        gpu.admit = b;
        let mut runs = Vec::new();
        for prefill in [max_rows, 1] {
            gpu.prefill = prefill;
            serve(&mut gpu, &requests, None)?;
            let run = serve(&mut gpu, &requests, None)?;
            ok &= run.outputs == reference;
            runs.push(run);
        }
        let (a, c) = (&runs[0], &runs[1]);
        println!(
            "{b:>5}  {:>5}  {:>8.1}  {:>11.1}  {:>8.2} ms     {:>5}  {:>8.1}  {:>11.1}  {:>8.2} ms",
            a.steps,
            a.tokens as f64 / a.seconds,
            generated as f64 / a.seconds,
            mean_ms(a),
            c.steps,
            c.tokens as f64 / c.seconds,
            generated as f64 / c.seconds,
            mean_ms(c)
        );
    }
    gpu.prefill = max_rows;
    println!(
        "every run's requests the CPU's tokens: {}",
        if ok { "yes" } else { "NO" }
    );
    if !ok {
        return Err("batched serving on the GPU differs from the CPU".into());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn gpu_serve(_: &Path, _: &Path, _: usize) -> Result<()> {
    Err("the GPU forward pass is for Linux, where NVIDIA's driver is libcuda.so.1".into())
}

#[cfg(not(target_os = "linux"))]
fn gpu_check(_: &Path, _: &Path, _: usize) -> Result<()> {
    Err("the GPU forward pass is for Linux, where NVIDIA's driver is libcuda.so.1".into())
}

#[cfg(not(target_os = "linux"))]
fn gpu_tp(_: &Path, _: &Path, _: usize, _: usize) -> Result<()> {
    Err("the GPU forward pass is for Linux, where NVIDIA's driver is libcuda.so.1".into())
}

// Tensor parallelism (NovaComp's docs/DISTRIBUTED.md, P4b): the model split over `ranks` GPUs against one GPU. First
// step by step, both given the same tokens (the prompt, then one GPU's choices): the logits, and the token each
// chose. Then each generating on its own: the tokens, which must be the same, and the rate.
#[cfg(target_os = "linux")]
fn gpu_tp(file: &Path, kernels: &Path, ranks: usize, n: usize) -> Result<()> {
    let model = Model::new(WeightsFile::open(file)?)?;
    let tokenizer = Tokenizer::from_json(model.weights().tokenizer()?)?;
    let prompt = tokenizer.encode("The lighthouse keeper climbed the stairs every evening, and");
    let capacity = prompt.len() + n;
    let mut one = novalm::gpu::GpuModel::new(&model, kernels, capacity, false)?;
    let t0 = Instant::now();
    let mut tp = novalm::gpu_tp::GpuTpModel::new(&model, kernels, capacity, ranks)?;
    println!(
        "{}: split over {ranks} GPUs in {:.2} s, {:.1} MiB of weights on each",
        file.display(),
        t0.elapsed().as_secs_f64(),
        tp.weight_bytes() as f64 / (1 << 20) as f64
    );

    let (mut worst, mut same, mut steps) = (0.0f32, 0, 0);
    let mut token = prompt[0];
    for i in 0..capacity - 1 {
        let a = one.forward(token)?;
        let b = tp.forward(token)?;
        let top = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let diff = a.iter().zip(&b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()));
        worst = worst.max(diff / top);
        steps += 1;
        same += usize::from(argmax(&a) == argmax(&b) && Some(argmax(&a) as u32) == tp.next());
        token = if i + 1 < prompt.len() {
            prompt[i + 1]
        } else {
            argmax(&a) as u32
        };
    }
    println!(
        "{steps} steps: logits within {worst:.2e} of one GPU's (relative), the same next token at {same} of {steps}"
    );

    let steps = capacity - 1;
    one.reset()?;
    let t = Instant::now();
    for &p in &prompt {
        one.step(Some(p))?;
    }
    let mut a = vec![one.next()?];
    while a.len() < n {
        one.step(None)?;
        a.push(one.next()?);
    }
    let one_rate = steps as f64 / t.elapsed().as_secs_f64();
    tp.reset()?;
    let t = Instant::now();
    for &p in &prompt {
        tp.step(Some(p))?;
    }
    let mut b = vec![tp.next().unwrap()];
    while b.len() < n {
        tp.step(None)?;
        b.push(tp.next().unwrap());
    }
    let tp_rate = steps as f64 / t.elapsed().as_secs_f64();
    println!(
        "generated {n} tokens: {} ({}); one GPU {one_rate:.1} tokens/s, {ranks} GPUs {tp_rate:.1} tokens/s (every launch made each step, no CUDA graph)",
        if a == b { "the same tokens" } else { "DIFFERENT tokens" },
        tokenizer.decode(&b, false).trim()
    );
    if a != b {
        return Err("tensor parallelism gave other tokens than one GPU".into());
    }
    Ok(())
}

// The logits after each of the tokens, fed in order on a contiguous cache: the reference for another forward pass
fn logits(file: &Path, tokens: &[&str]) -> Result<()> {
    let model = Model::new(WeightsFile::open(file)?)?;
    let tokens: Vec<u32> = tokens
        .iter()
        .map(|t| t.parse())
        .collect::<std::result::Result<_, _>>()?;
    let mut cache = KvCache::new(&model.config, tokens.len());
    for l in model.prefill(&tokens, &mut cache)? {
        let line: Vec<String> = l.iter().map(|x| format!("{x:.9e}")).collect();
        println!("{}", line.join(" "));
    }
    Ok(())
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / 1048576.0
}

fn kv_bench(file: &Path) -> Result<()> {
    let model = Model::new(WeightsFile::open(file)?)?;
    let tokenizer = Tokenizer::from_json(model.weights().tokenizer()?)?;
    let c = &model.config;
    let per_token = c.kv_per_token() * 4; // f32 keys and values
    let story = tokenizer.encode(&STORY.repeat(4));
    const BLOCK: usize = 16;
    const MAX_CONTEXT: usize = 256;
    println!(
        "{}: {} layers x {} KV heads x {} = {} values a token: {:.1} KiB of f32 keys and values; blocks of {BLOCK} tokens",
        file.display(),
        c.layers,
        c.kv_heads,
        c.head_dim,
        c.kv_per_token(),
        per_token as f64 / 1024.0
    );

    // 1. Twelve requests of different lengths, served together; a contiguous cache reserves the longest context
    // allowed for each, since how long a request will run is not known when it starts
    let requests: Vec<Request> = (0..12)
        .map(|i| Request {
            prompt: story[i * 7..i * 7 + 4 + (i * 37) % 61].to_vec(),
            out: 8 + (i * 53) % 89,
        })
        .collect();
    let tokens: usize = requests.iter().map(|r| r.prompt.len() + r.out).sum();
    let t0 = Instant::now();
    let mut flat: Vec<KvCache> = requests.iter().map(|_| KvCache::new(c, MAX_CONTEXT)).collect();
    let a = serve(&model, &requests, &mut flat)?;
    let flat_secs = t0.elapsed().as_secs_f64();
    let flat_bytes: usize = flat.iter().map(KvCache::bytes).sum();

    let t0 = Instant::now();
    let mut pool = BlockPool::new(c, requests.len() * MAX_CONTEXT / BLOCK, BLOCK);
    let seqs: Vec<SeqId> = requests.iter().map(|_| pool.new_sequence()).collect();
    let mut paged = (pool, seqs);
    let b = serve(&model, &requests, &mut paged)?;
    let paged_secs = t0.elapsed().as_secs_f64();
    let peak = paged.0.stats().peak_blocks_in_use * paged.0.block_bytes();
    if a != b {
        return Err("the paged cache's tokens differ from the contiguous cache's".into());
    }
    println!(
        "\n1. {} requests, {tokens} tokens in all (prompts 4-64, outputs 8-96), at most {MAX_CONTEXT} tokens each",
        requests.len()
    );
    println!(
        "   contiguous, {MAX_CONTEXT} reserved each: {:>7.1} MiB, {:.1} tokens/s",
        mib(flat_bytes),
        tokens as f64 / flat_secs
    );
    println!(
        "   paged, at the peak:            {:>7.1} MiB, {:.1} tokens/s",
        mib(peak),
        tokens as f64 / paged_secs
    );
    println!(
        "   the tokens themselves:         {:>7.1} MiB; the same tokens from both caches",
        mib(tokens * per_token)
    );

    // 2. One long prompt, eight continuations (the samples of one request): without sharing each holds, and computes,
    // the prompt; forked, the prompt is computed and held once
    let prompt = story[..200].to_vec();
    let (samples, out) = (8, 24);
    let t0 = Instant::now();
    let mut flat_runs = Vec::new();
    let mut flat_bytes = 0;
    for s in 0..samples {
        let mut cache = KvCache::new(c, prompt.len() + out);
        let logits = model.prefill(&prompt, &mut cache)?.pop().unwrap();
        let mut toks = vec![nth_best(&logits, s)];
        while toks.len() < out {
            let l = model.forward(*toks.last().unwrap(), &mut cache)?;
            toks.push(argmax(&l) as u32);
        }
        flat_bytes += cache.bytes();
        flat_runs.push(toks);
    }
    let flat_secs = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let mut pool = BlockPool::new(c, 128, BLOCK);
    let root = pool.new_sequence();
    let logits = model.prefill(&prompt, &mut pool.view(root))?.pop().unwrap();
    let seqs: Vec<SeqId> = (0..samples).map(|_| pool.fork(root)).collect();
    pool.free_sequence(root);
    let mut paged_runs = Vec::new();
    for (s, &seq) in seqs.iter().enumerate() {
        let mut toks = vec![nth_best(&logits, s)];
        while toks.len() < out {
            let l = model.forward(*toks.last().unwrap(), &mut pool.view(seq))?;
            toks.push(argmax(&l) as u32);
        }
        paged_runs.push(toks);
    }
    let paged_secs = t0.elapsed().as_secs_f64();
    if flat_runs != paged_runs {
        return Err("the forked sequences' tokens differ from the contiguous runs'".into());
    }
    let stats = pool.stats();
    println!(
        "\n2. one prompt of {} tokens, {samples} continuations of {out} tokens",
        prompt.len()
    );
    println!(
        "   contiguous, a cache each:      {:>7.1} MiB, {:.2} s (the prompt computed {samples} times)",
        mib(flat_bytes),
        flat_secs
    );
    println!(
        "   paged, forked from one:        {:>7.1} MiB, {:.2} s (the prompt computed once; {} blocks copied on write)",
        mib(stats.peak_blocks_in_use * pool.block_bytes()),
        paged_secs,
        stats.copies
    );
    println!("   the same tokens from both");
    Ok(())
}

// The token with the n-th largest logit (0: the most likely)
fn nth_best(logits: &[f32], n: usize) -> u32 {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    order[n] as u32
}

// "300MiB", "2GiB", "1000000"
fn parse_size(s: &str) -> Result<usize> {
    let units = [("KiB", 1usize << 10), ("MiB", 1 << 20), ("GiB", 1 << 30), ("B", 1)];
    for (suffix, scale) in units {
        if let Some(n) = s.strip_suffix(suffix) {
            return Ok((n.trim().parse::<f64>()? * scale as f64) as usize);
        }
    }
    Ok(s.parse()?)
}

fn plan(file: &Path, budget: &str) -> Result<()> {
    let model = Model::new(WeightsFile::open(file)?)?;
    let c = &model.config;
    let p = Plan::new(
        c,
        model.weights().tensor_bytes(),
        parse_size(budget)?,
        16,
        c.max_positions,
    )?;
    println!("a budget of {:.1} MiB for {}:", mib(p.budget), file.display());
    println!("  weights                 {:>8.1} MiB", mib(p.weights));
    println!(
        "  a forward pass          {:>8.1} MiB (at {} tokens of context)",
        mib(p.scratch),
        c.max_positions
    );
    println!(
        "  keys and values         {:>8.1} MiB: {} blocks of {} tokens ({:.1} KiB a token), {} tokens in all",
        mib(p.blocks * p.block_bytes),
        p.blocks,
        p.block_tokens,
        (p.block_bytes / p.block_tokens) as f64 / 1024.0,
        p.tokens()
    );
    println!(
        "  sequences at the longest context ({}): {} at once",
        c.max_positions,
        p.blocks / p.blocks_for(c.max_positions)
    );
    Ok(())
}

fn serve_bench(file: &Path, budget: &str) -> Result<()> {
    let model = Model::new(WeightsFile::open(file)?)?;
    let tokenizer = Tokenizer::from_json(model.weights().tokenizer()?)?;
    let c = &model.config;
    let story = tokenizer.encode(&STORY.repeat(4));
    let requests: Vec<novalm::Request> = (0..16)
        .map(|i| novalm::Request {
            prompt: story[i * 5..i * 5 + 8 + (i * 29) % 57].to_vec(),
            max_tokens: 8 + (i * 47) % 81,
        })
        .collect();
    let plan = Plan::new(c, model.weights().tensor_bytes(), parse_size(budget)?, 16, 256)?;
    let worst: usize = requests
        .iter()
        .map(|r| plan.blocks_for(r.prompt.len() + r.max_tokens))
        .sum();
    println!(
        "{} requests (prompts 8-64 tokens, up to 8-88 more); their worst cases take {worst} blocks; the budget, {:.1} MiB, holds {} beside the weights",
        requests.len(),
        mib(plan.budget),
        plan.blocks
    );
    let mut outputs = Vec::new();
    for policy in [Policy::Reserve, Policy::Preempt] {
        let mut engine = Engine::new(&model, c, plan, policy);
        for r in &requests {
            engine.submit(r.clone())?;
        }
        let t0 = Instant::now();
        let r = engine.run()?;
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "  {policy:?}: {} tokens in {} steps, {:.1} sequences at once, peak {} of {} blocks, {} preemptions ({} tokens recomputed), {:.2} s",
            r.generated,
            r.steps,
            r.running_sum as f64 / r.steps as f64,
            r.peak_blocks,
            plan.blocks,
            r.preemptions,
            r.recomputed,
            secs
        );
        outputs.push(r.outputs);
    }
    if outputs[0] != outputs[1] {
        return Err("the two policies' tokens differ".into());
    }
    println!("  the same tokens for every request under both policies");
    Ok(())
}
