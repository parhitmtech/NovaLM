//! NovaLM: language-model weights, inference and a paged KV cache for the Nova language (docs/DESIGN.md).
//!
//! L1, model weights:
//! - [`safetensors`] reads the format models are published in on the Hugging Face Hub;
//! - [`weights`] is Nova's own, `.nvw`: one file holding a model's tensors, configuration and tokenizer, each tensor a
//!   page-aligned section with a checksum, opened by mapping it into memory.
//!
//! L2, inference:
//! - [`tokenizer`] is byte-level BPE from a model's tokenizer.json;
//! - [`model`] is the Llama forward pass (RoPE, RMSNorm, grouped-query attention, SwiGLU) on a mapped weights file.
//!
//! L3, the KV cache: [`kv`], contiguous ([`KvCache`]) or paged ([`BlockPool`]: blocks, block tables, sequences that
//! share a prompt's blocks and copy a shared block on their first write to it).
//!
//! L4, serving within a memory budget: [`serve`]. L5, the C interface: [`ffi`].
//!
//! L6, rollouts for training: [`rollout`], a group of samples per prompt sharing its blocks, their log-probabilities
//! as the trainer computes them, and a prefix cache across training steps tied to the weights' version.
//!
//! L7, the forward pass on a GPU: [`gpu`], NovaComp's Nova kernels (compiled by Triton) launched through the CUDA
//! driver, which is opened at run time, so NovaLM builds and runs without CUDA (Linux).
//!
//! No dependencies: NovaLM is compiled into Nova's runtime, as NovaDB is, so using it downloads nothing.

pub mod ffi;
pub mod gpu;
pub mod gpu_batch;
pub mod gpu_tp;
pub mod json;
pub mod kv;
mod map;
pub mod model;
pub mod rollout;
pub mod safetensors;
pub mod serve;
pub mod tiny;
pub mod tokenizer;
pub mod tp;
pub mod weights;

pub use kv::{BlockPool, KvCache, KvStore, SeqId};
pub use model::{Config, Model};
pub use rollout::{PrefixCache, Sampling};
pub use serve::{Engine, Plan, Policy, Request};
pub use tokenizer::Tokenizer;
pub use weights::{Dtype, TensorRef, WeightsFile};

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Reading or writing a file failed: the file and the system's reason
    Io(String),
    /// A file that is not what it should be (not safetensors, not a weights file, damaged): what is wrong with it
    Format(String),
    /// The KV cache has no room for another token: what it holds
    CacheFull(String),
}

impl Error {
    pub(crate) fn io(path: &std::path::Path, e: std::io::Error) -> Error {
        Error::Io(format!("{}: {e}", path.display()))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(why) => write!(f, "{why}"),
            Error::Format(why) => write!(f, "{why}"),
            Error::CacheFull(why) => write!(f, "the KV cache is full: {why}"),
        }
    }
}

impl std::error::Error for Error {}
