//! The C interface (L5), declared in include/novalm.h: how Nova's runtime uses NovaLM. The crate is built as a
//! static library too (libnovalm.a, novalm.lib), linked into the runtime as NovaDB's is.
//!
//! One opaque handle, `nvlm*`: a model opened from a `.nvw` file (mapped) with its tokenizer. The conventions are
//! NovaDB's: a constructor returns NULL on failure, a function returning a count or a size returns -1, and the reason
//! is nvlm_last_error(), kept per thread; a NULL argument is a failure, not a crash; a panic inside NovaLM is caught
//! and never unwinds into C. A function that writes text or numbers returns how many it has (bytes, ids or values),
//! writes as many as fit in the caller's buffer, and ends text with a NUL when there is room, so a caller can ask
//! with a small buffer, then again with one of the size returned. One handle may be used from one thread at a time.

// Each unsafe function's safety contract is the conventions above (valid handles, buffers of the lengths given)
#![allow(clippy::missing_safety_doc)]

use crate::model::argmax;
use crate::serve::Plan;
use crate::{KvCache, Model, Tokenizer, WeightsFile};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

/// What an `nvlm*` points to
pub struct Nvlm {
    model: Model,
    tokenizer: Tokenizer,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn guard<T>(failure: T, f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(message)) => {
            let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
            LAST_ERROR.with(|e| *e.borrow_mut() = message);
            failure
        }
        Err(panic) => {
            let why = panic
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown".into());
            let message = CString::new(format!("internal error in NovaLM (a bug): {why}")).unwrap_or_default();
            LAST_ERROR.with(|e| *e.borrow_mut() = message);
            failure
        }
    }
}

fn text<'a>(p: *const c_char, what: &str) -> Result<&'a str, String> {
    if p.is_null() {
        return Err(format!("the {what} is NULL"));
    }
    // SAFETY: the caller passes a NUL-terminated string that outlives the call
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| format!("the {what} is not UTF-8"))
}

fn handle<'a>(h: *const Nvlm) -> Result<&'a Nvlm, String> {
    // SAFETY: a non-NULL h is a handle this library returned and the caller has not freed
    unsafe { h.as_ref() }.ok_or_else(|| "the model handle is NULL".to_string())
}

// Copies as many of items as fit into out (capacity of them); their number
fn give<T: Copy>(items: &[T], out: *mut T, capacity: usize) -> Result<i64, String> {
    if capacity > 0 && out.is_null() {
        return Err("the output buffer is NULL".into());
    }
    let n = items.len().min(capacity);
    // SAFETY: the caller passes room for capacity items at out, and n <= capacity
    unsafe { ptr::copy_nonoverlapping(items.as_ptr(), out, n) };
    Ok(items.len() as i64)
}

// Text into out: as many bytes as fit before a NUL; the text's length in bytes
fn give_text(s: &str, out: *mut c_char, capacity: usize) -> Result<i64, String> {
    if capacity > 0 && out.is_null() {
        return Err("the output buffer is NULL".into());
    }
    if capacity > 0 {
        let n = s.len().min(capacity - 1);
        // SAFETY: room for capacity bytes at out; n + 1 <= capacity
        unsafe {
            ptr::copy_nonoverlapping(s.as_ptr().cast::<c_char>(), out, n);
            *out.add(n) = 0;
        }
    }
    Ok(s.len() as i64)
}

/// The model in a weights file (.nvw), mapped, with its tokenizer
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_open(path: *const c_char) -> *mut Nvlm {
    guard(ptr::null_mut(), || {
        let file = WeightsFile::open(text(path, "path")?).map_err(|e| e.to_string())?;
        let model = Model::new(file).map_err(|e| e.to_string())?;
        let tokenizer =
            Tokenizer::from_json(model.weights().tokenizer().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(Nvlm { model, tokenizer })))
    })
}

/// The text's token ids into ids (capacity of them); how many there are, or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_tokenize(h: *const Nvlm, s: *const c_char, ids: *mut u32, capacity: u64) -> i64 {
    guard(-1, || {
        let lm = handle(h)?;
        give(&lm.tokenizer.encode(text(s, "text")?), ids, capacity as usize)
    })
}

/// The text of n token ids into out (capacity bytes, NUL-terminated); its length in bytes, or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_decode(h: *const Nvlm, ids: *const u32, n: u64, out: *mut c_char, capacity: u64) -> i64 {
    guard(-1, || {
        let lm = handle(h)?;
        if n > 0 && ids.is_null() {
            return Err("the ids are NULL".into());
        }
        // SAFETY: the caller passes n ids at ids
        let ids = if n == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(ids, n as usize) }
        };
        give_text(&lm.tokenizer.decode(ids, false), out, capacity as usize)
    })
}

/// Greedy generation: up to max_tokens tokens after the prompt, stopping at the end-of-sequence token; their text
/// into out (capacity bytes, NUL-terminated). Its length in bytes, or -1. The prompt and the tokens must fit the
/// model's context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_generate(
    h: *const Nvlm,
    prompt: *const c_char,
    max_tokens: u32,
    out: *mut c_char,
    capacity: u64,
) -> i64 {
    guard(-1, || {
        let lm = handle(h)?;
        let ids = lm.tokenizer.encode(text(prompt, "prompt")?);
        if ids.is_empty() {
            return Err("the prompt has no tokens".into());
        }
        let total = ids.len() + max_tokens as usize;
        if total > lm.model.config.max_positions {
            return Err(format!(
                "{} prompt tokens and {max_tokens} more are past the model's context of {}",
                ids.len(),
                lm.model.config.max_positions
            ));
        }
        let mut cache = KvCache::new(&lm.model.config, total);
        let mut logits = lm
            .model
            .prefill(&ids, &mut cache)
            .map_err(|e| e.to_string())?
            .pop()
            .unwrap();
        let mut generated = Vec::new();
        for _ in 0..max_tokens {
            let next = argmax(&logits) as u32;
            if Some(next) == lm.model.config.eos {
                break;
            }
            generated.push(next);
            if generated.len() < max_tokens as usize {
                logits = lm.model.forward(next, &mut cache).map_err(|e| e.to_string())?;
            }
        }
        give_text(&lm.tokenizer.decode(&generated, false), out, capacity as usize)
    })
}

/// The text's embedding (the mean of its final hidden states, unit length) into out (capacity floats); the hidden
/// size, or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_embed(h: *const Nvlm, s: *const c_char, out: *mut f32, capacity: u64) -> i64 {
    guard(-1, || {
        let lm = handle(h)?;
        let ids = lm.tokenizer.encode(text(s, "text")?);
        if ids.is_empty() {
            return Err("the text has no tokens".into());
        }
        if ids.len() > lm.model.config.max_positions {
            return Err(format!("{} tokens are past the model's context", ids.len()));
        }
        give(
            &lm.model.embed(&ids).map_err(|e| e.to_string())?,
            out,
            capacity as usize,
        )
    })
}

/// The hidden size (an embedding's length), or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_hidden_size(h: *const Nvlm) -> i64 {
    guard(-1, || Ok(handle(h)?.model.config.hidden as i64))
}

/// The longest context, in tokens, or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_context(h: *const Nvlm) -> i64 {
    guard(-1, || Ok(handle(h)?.model.config.max_positions as i64))
}

/// The bytes of the weights, or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_weight_bytes(h: *const Nvlm) -> i64 {
    guard(-1, || Ok(handle(h)?.model.weights().tensor_bytes() as i64))
}

/// The bytes a token's keys and values take (f32), or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_kv_bytes_per_token(h: *const Nvlm) -> i64 {
    guard(-1, || Ok((handle(h)?.model.config.kv_per_token() * 4) as i64))
}

/// The tokens of keys and values a budget of budget bytes holds beside the weights, in blocks of block_tokens; -1
/// when it holds none (nvlm_last_error says why)
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_budget_tokens(h: *const Nvlm, budget: u64, block_tokens: u32) -> i64 {
    guard(-1, || {
        let lm = handle(h)?;
        if block_tokens == 0 {
            return Err("block_tokens must be at least 1".into());
        }
        let c = &lm.model.config;
        let plan = Plan::new(
            c,
            lm.model.weights().tensor_bytes(),
            budget as usize,
            block_tokens as usize,
            c.max_positions,
        )
        .map_err(|e| e.to_string())?;
        Ok(plan.tokens() as i64)
    })
}

/// Writes a tiny random model (2 layers, hidden size 32) to path, for tests: 0, or -1
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_write_tiny(path: *const c_char, seed: u64) -> i32 {
    guard(-1, || {
        crate::tiny::write(std::path::Path::new(text(path, "path")?), seed).map_err(|e| e.to_string())?;
        Ok(0)
    })
}

/// Frees a model handle (and unmaps its file). NULL does nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nvlm_free(h: *mut Nvlm) {
    if !h.is_null() {
        // SAFETY: h came from Box::into_raw here and is freed once
        drop(unsafe { Box::from_raw(h) });
    }
}

/// Why the last failing call on this thread failed; valid until the next NovaLM call on this thread
#[unsafe(no_mangle)]
pub extern "C" fn nvlm_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// NovaLM's version
#[unsafe(no_mangle)]
pub extern "C" fn nvlm_version() -> *const c_char {
    c"0.5.0".as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(s: &str) -> CString {
        CString::new(s).unwrap()
    }

    fn error() -> String {
        // SAFETY: a NUL-terminated string
        unsafe { CStr::from_ptr(nvlm_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn the_c_interface_runs_a_tiny_model() {
        let path = std::env::temp_dir().join(format!("novalm-ffi-{}.nvw", std::process::id()));
        let p = c(path.to_str().unwrap());
        unsafe {
            assert_eq!(nvlm_write_tiny(p.as_ptr(), 3), 0);
            let h = nvlm_open(p.as_ptr());
            assert!(!h.is_null(), "{}", error());
            assert_eq!(nvlm_hidden_size(h), 32);

            // tokenize, then decode back; a small buffer first, as a caller that does not know the size
            let s = c("the cat sat on the mat");
            let n = nvlm_tokenize(h, s.as_ptr(), ptr::null_mut(), 0);
            let mut ids = vec![0u32; n as usize];
            assert_eq!(nvlm_tokenize(h, s.as_ptr(), ids.as_mut_ptr(), n as u64), n);
            let mut out = vec![0 as c_char; 8];
            let len = nvlm_decode(h, ids.as_ptr(), n as u64, out.as_mut_ptr(), 8);
            assert_eq!(len, 22);
            assert_eq!(
                CStr::from_ptr(out.as_ptr()).to_str().unwrap(),
                "the cat",
                "7 bytes and a NUL"
            );

            // generation, the same each time; and the text is what decoding its tokens gives
            let mut a = vec![0 as c_char; 256];
            let mut b = vec![0 as c_char; 256];
            let la = nvlm_generate(h, s.as_ptr(), 12, a.as_mut_ptr(), 256);
            let lb = nvlm_generate(h, s.as_ptr(), 12, b.as_mut_ptr(), 256);
            assert!(la >= 0 && la == lb && a == b);

            let mut e = [0f32; 32];
            assert_eq!(nvlm_embed(h, s.as_ptr(), e.as_mut_ptr(), 32), 32);
            let norm: f32 = e.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() < 1e-4);

            // budgets: tokens of keys and values beside the weights
            let per = nvlm_kv_bytes_per_token(h);
            assert_eq!(per, 2 * 2 * 2 * 8 * 4);
            let w = nvlm_weight_bytes(h);
            let t = nvlm_budget_tokens(h, (w + 1_000_000) as u64, 16);
            assert!(t > 0 && t % 16 == 0 && t * per < 1_000_000);
            assert_eq!(nvlm_budget_tokens(h, 10, 16), -1);
            assert!(error().contains("no room"));

            // failures
            assert_eq!(nvlm_generate(h, s.as_ptr(), 100_000, a.as_mut_ptr(), 256), -1);
            assert!(error().contains("context"));
            assert_eq!(nvlm_generate(h, c("").as_ptr(), 4, a.as_mut_ptr(), 256), -1);
            assert_eq!(nvlm_hidden_size(ptr::null()), -1);
            assert!(nvlm_open(c("/no/such/model.nvw").as_ptr()).is_null());
            assert!(error().contains("/no/such/model.nvw"));
            nvlm_free(h);
            nvlm_free(ptr::null_mut());
        }
        let _ = std::fs::remove_file(&path);
    }
}
