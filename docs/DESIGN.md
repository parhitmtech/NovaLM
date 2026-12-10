# NovaLM: model weights, inference and a paged KV cache for Nova

A design for the LLM-infrastructure step of the Nova roadmap, after the memory-budgets work
([NovaQuantum docs/MEMORY_BUDGETS.md](https://github.com/parhitmtech/NovaQuantum/blob/main/docs/MEMORY_BUDGETS.md)).
Status: **proposal**, built milestone by milestone below.

## 1. The problem

Running a language model is mostly a memory problem:

- **Weights** are the first thing loaded and the largest thing that never changes. Formats built for training
  (PyTorch's pickled `.pt`, or safetensors with a JSON header) are parsed and copied before the first token. A format
  in the layout the kernels read, page-aligned, can be mapped and used where it lies: loading becomes instant, and
  processes on one machine share one copy through the page cache.
- **The KV cache** grows with every token of every sequence. Allocated contiguously for the longest sequence allowed,
  most of it sits empty: vLLM measured 60–80% of KV memory wasted that way in earlier systems. Paged (fixed-size
  blocks, a block table per sequence), it holds what is used, and sequences that share a prefix (a system prompt,
  the beams of a search) share its blocks.
- **The budget** decides everything else: how many tokens and sequences fit, when to evict or recompute. That is a
  formula in the model's shape, which a compiler knows, and which Nova's memory budgets already reason about.

## 2. Goals

1. **A weights format of Nova's own**, `.nvw`: one file, each tensor a page-aligned section in the layout inference
   reads, with dtype, shape and checksum; opened by mapping, in milliseconds, whatever the model's size. Converted
   from safetensors, downloaded from the Hugging Face Hub.
2. **Inference that is checked, not trusted**: a Llama-architecture forward pass (RoPE, RMSNorm, SwiGLU, grouped-query
   attention), the byte-level BPE tokenizer, and generation, matching Hugging Face transformers' logits and greedy
   tokens on SmolLM2-135M.
3. **A paged KV cache**: blocks, block tables, a free list; prefix sharing with reference counts and copy-on-write;
   measured against a contiguous cache for memory held and throughput.
4. **The cache's size from a budget**: KV bytes per token are known before the program runs
   (2 × layers × KV heads × head dim × bytes), so `@memory` gives the blocks there are, and the compiler and runtime
   decide batch size, context length and what to do when blocks run out.
5. **In Nova**: a C interface and `lm_*` built-ins, as NovaDB's `vdb_*` are, so a Nova program loads a model, generates,
   and retrieves (NovaDB) for RAG.

Not goals for now: training, GPU kernels (later, on SOL), models beyond the Llama family.

## 3. The first model: SmolLM2-135M

| | |
|---|---|
| Architecture | Llama: RMSNorm, RoPE (θ = 100000), SwiGLU, grouped-query attention, tied embeddings |
| Size | 30 layers, hidden 576, 9 query heads and 3 KV heads of 64, MLP 1536, vocabulary 49152 |
| Weights | 135M parameters: 270 MB in bf16 |
| KV cache | 2 × 30 × 3 × 64 = 11,520 values a token: 22.5 KiB in bf16, 45 KiB in f32. 8,192 tokens: 180 MiB in bf16 |

Grouped-query attention is why it was chosen over GPT-2: 3 KV heads for 9 query heads makes the cache a third of
full multi-head attention's, which is the shape KV-cache work targets today. Small enough to check every number on a
CPU; the same code runs TinyLlama-1.1B, where memory starts to matter.

## 4. Design

### 4.1 The weights file (L1)

The container is NovaDB's index format ([NovaDB src/file.rs](https://github.com/parhitmtech/NovaDB/blob/main/src/file.rs)),
which was designed to be shared: a one-page header, a table of sections, each section page-aligned with an FNV-1a
checksum. A weights file adds, per tensor, its name, dtype and shape (a section of metadata), and the model's
configuration (`config.json`, kept verbatim) and tokenizer (`tokenizer.json`), so one `.nvw` file is a whole model.

- **Layout for reading.** Each matrix is stored as the matmul reads it. Weights stay in their dtype (bf16) by default;
  a conversion option stores f32 (twice the bytes, no conversion while computing).
- **Opened by mapping**, checked as NovaDB checks an index: header, sections, shapes against the configuration on
  open; checksums by `verify`.
- **Fetched** from the Hub with `curl` (NovaLM has no dependencies, and no TLS of its own), then converted:
  safetensors is an 8-byte length, a JSON header naming each tensor's dtype, shape and byte range, and the raw bytes.

### 4.2 Inference (L2)

f32 arithmetic on bf16 weights converted as they are read, one token at a time after the prompt. The tokenizer is
byte-level BPE from `tokenizer.json` (its merges and pre-tokenizer). Checked against transformers: the logits of a
fixed prompt (largest difference), and the greedy continuation token for token.

### 4.3 The KV cache (L3)

- **Contiguous** (the baseline): `[layers][KV heads][max tokens][head dim]` per sequence, allocated for the longest
  sequence allowed.
- **Paged**: a pool of blocks of B tokens (B = 16) for all sequences; each sequence a block table, a list of block ids.
  Attention reads K and V through the table. A full block is never copied; a new token takes the next slot or a new
  block from the free list.
- **Shared prefixes**: a block has a reference count; sequences forked from one (beams, samples of one prompt) share
  its blocks, and the first write to a shared block copies it (copy-on-write).
- **When blocks run out**: stop admitting, preempt a sequence and recompute it later, or evict. Which, and when, is
  where the budget comes in.

Measured: memory held for a mix of sequence lengths, against contiguous; blocks saved by sharing; tokens per second.

### 4.4 Budgets (L4)

A token's KV bytes are a constant of the model; the weights' bytes are known when the file is opened. So under
`@memory(B)` the blocks there are is `(B − weights − activations) / (block bytes)`, known before the first token, and a
request that cannot fit is refused up front, not killed halfway. The same formula picks a batch size and a context
length, and tells the runtime when to preempt. This is NovaQuantum's peak-memory analysis applied to a cache.

### 4.5 In Nova (L5)

A C interface (`nvlm_open`, `nvlm_generate`, `nvlm_tokenize`, ...) and `lm_*` built-ins, as NovaDB's `vdb_*`: NovaLM
as a submodule of NovaComp, built by cargo into the runtime. A RAG example: embed and store passages in NovaDB,
retrieve, and generate with NovaLM.

### 4.6 Rollouts for training (L6)

Reinforcement learning from a model's own samples (PPO, GRPO) generates a group of samples per prompt, then needs
each sample's log-probabilities under the policy being trained and under a frozen reference model. The KV cache's
work there differs from serving's:
- a group's samples share their prompt, fed once and forked;
- groups that do not fit run in waves, each sample on its own random stream, so a budget changes the time and not
  the samples;
- the sampler records log-probabilities as the trainer computes them, and the trainer's scoring, teacher-forced
  through the same cache, agrees exactly;
- a prefix cache keeps prompts across steps, tied to the weights: the policy's is invalidated by each update, and the
  reference model's lasts the run.

The gradient step itself is not NovaLM's (it has no backward pass); the cache is what it shares with inference.

## 5. Milestones

| | What | Tested by |
|---|---|---|
| **L1** | The `.nvw` format, safetensors conversion, fetching, mapped open | Every tensor of SmolLM2-135M byte-identical to safetensors; open time; damage found |
| **L2** | Llama forward pass, tokenizer, generation | Logits and greedy tokens against transformers |
| **L3** | Paged KV cache, prefix sharing, copy-on-write | Same tokens as the contiguous cache; memory held and throughput |
| **L4** | KV budgets: blocks from `@memory`, admission and preemption | Golden diagnostics; a workload that fits by construction |
| **L5** | C interface, `lm_*` built-ins in Nova, a RAG example with NovaDB | Golden tests in NovaComp |
| **L6** | Rollouts for training: shared prompts, waves, log-probabilities, a prefix cache tied to the weights | Sampler's log-probabilities equal to the trainer's; samples independent of waves; tokens fed and time against plain |

Later: int8 and int4 weights (grouped), an int8 KV cache, kernels on GPU (SOL), longer contexts (sliding windows).

## 6. Prior work

| Work | What it does | Here |
|---|---|---|
| vLLM, PagedAttention (Kwon et al., SOSP 2023) | Paged KV cache, block tables, copy-on-write sharing | L3's design and its baseline numbers |
| SGLang, RadixAttention | Prefix sharing through a radix tree of cached prefixes | Beyond L3's fork-based sharing |
| llama.cpp, GGUF | One-file, mmap-able weights, quantized; CPU inference | L1's closest relative; GGUF stores metadata as key-value pairs |
| safetensors | A JSON header and raw tensors, zero-copy where aligned | L1's input format |
| OpenRLHF, verl, TRL (with vLLM or SGLang for generation) | RL training with an inference engine for rollouts, weights synced to it after each update | L6's setting; here the engine and the trainer's scoring share one cache and agree exactly |
| FlashAttention, FlashDecoding | Attention kernels that never materialize the score matrix | Later, on GPU |

What is Nova's own: the cache's size and the admission decisions come from a compile-time budget, in the same
framework that checks a training step's peak memory.
