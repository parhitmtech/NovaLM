//! novalm: models as Nova's weights files.
//!
//!   novalm fetch HuggingFaceTB/SmolLM2-135M models/SmolLM2-135M     download a model's files from the Hugging Face Hub
//!   novalm convert models/SmolLM2-135M smollm2-135m.nvw [--f32]     safetensors, config and tokenizer to one .nvw file
//!   novalm info smollm2-135m.nvw                                    what the file holds, and how long opening it took
//!   novalm verify smollm2-135m.nvw [models/SmolLM2-135M]            checksums; and every tensor against the safetensors
//!   novalm generate smollm2-135m.nvw "Once upon a time" [--tokens 64]   greedy text, and how fast
//!
//! fetch uses curl (NovaLM has no dependencies, so no TLS of its own); a gated model needs HF_TOKEN set.

use novalm::json::Json;
use novalm::model::argmax;
use novalm::safetensors::SafeTensors;
use novalm::weights::{self, Dtype, WeightsFile};
use novalm::{KvCache, Model, Tokenizer};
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
        ["generate", file, prompt] => generate(Path::new(file), prompt, 64),
        ["generate", file, prompt, "--tokens", n] => n.parse().map_err(Into::into).and_then(|n| generate(Path::new(file), prompt, n)),
        _ => Err(
            "usage: novalm fetch REPO DIR | convert DIR OUT.nvw [--f32] | info FILE.nvw | verify FILE.nvw [DIR] | generate FILE.nvw PROMPT [--tokens N]".into(),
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
    let mut logits = model.prefill(&ids, &mut cache).pop().unwrap();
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
        logits = model.forward(next, &mut cache);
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
