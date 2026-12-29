# NovaLM

Language-model weights, inference and a paged KV cache for the [Nova](https://github.com/parhitmtech/NovaQuantum)
language, in Rust with no dependencies: it is compiled into Nova's runtime, as
[NovaDB](https://github.com/parhitmtech/NovaDB) is, so using it downloads nothing. The design and its milestones
are in [docs/DESIGN.md](docs/DESIGN.md).

## L1: Nova's weights file

A model is one `.nvw` file: its tensors, its `config.json` and its `tokenizer.json`. Each tensor is a page-aligned
section, in the layout inference reads, with a checksum. The file is opened by mapping it into memory, so opening
costs a few checks whatever the model's size, and the memory is the pages inference touches, shared between
processes through the page cache. It is NovaDB's index container, grown to hold hundreds of named sections
(`src/weights.rs` has the byte-by-byte format).

```
cargo build --release
novalm fetch HuggingFaceTB/SmolLM2-135M models/SmolLM2-135M     # from the Hugging Face Hub, with curl
novalm convert models/SmolLM2-135M smollm2-135m.nvw            # bf16 kept; --f32 to convert
novalm info smollm2-135m.nvw
novalm verify smollm2-135m.nvw models/SmolLM2-135M             # checksums, and every tensor against the source
```

SmolLM2-135M (Llama architecture, 30 layers, grouped-query attention with 3 KV heads for 9 query heads), on an
Intel Core Ultra 7 155H in WSL:

| | bf16 | f32 |
| --- | ---: | ---: |
| Tensors, parameters | 272, 134,515,008 | 272, 134,515,008 |
| File | 258.8 MiB | 515.3 MiB |
| Converted from safetensors | 1.69 s | 2.21 s |
| Opened (mapped) | 0.13 ms | 0.16 ms |
| Every checksum verified | 276 ms | 552 ms |

`verify` against the safetensors it came from: all 272 tensors the same, byte for byte in bf16 and value for value in
f32 (bf16 converts to f32 exactly), and the configuration and tokenizer unchanged.

```rust
let model = WeightsFile::open("smollm2-135m.nvw")?;          // mapped
let embed = model.tensor("model.embed_tokens.weight").unwrap();  // [49152, 576] bf16, where it lies
let row = (0..576).map(|j| embed.get(5 * 576 + j)).collect::<Vec<f32>>();
```

## L2: inference, checked against transformers

The Llama forward pass (`src/model.rs`): RMSNorm, rotary positions, grouped-query attention, a SwiGLU MLP, tied
embeddings. It reads the weights where they lie in the mapped file, bf16 widened to f32 as it is read, in f32
arithmetic, one token at a time. The tokenizer (`src/tokenizer.rs`) is byte-level BPE from the model's
tokenizer.json: special tokens, digits split, GPT-2's pre-tokenizer pattern, merges by rank.

```
novalm generate smollm2-135m.nvw "Once upon a time, there was a" --tokens 48
```

> Once upon a time, there was a little girl named Lily. She lived in a big house with her family, but she didn't
> have many toys to play with. One day, her mom told her that she could go to a special place called a "school" to learn

**Checked, not trusted.** `scripts/reference.py` runs Hugging Face transformers (torch 2.15, float32) on the same
weights and writes `tests/fixtures/smollm2-135m.json`. `tests/smollm2.rs` compares, and CI runs it on every push
(the model fetched and cached):

| | Result |
| --- | --- |
| Token ids, 7 strings (Unicode, emoji, digits, contractions, code, chat special tokens) | all identical, and decoded back to the same text |
| Most likely next token at every position of 3 prompts | all identical |
| The 20 largest logits at each prompt's last position | largest difference 2.2e-5 |
| Greedy continuations, 24 tokens for each prompt | all identical |

The bf16 file and the f32 file give the same results. One thread, Intel Core Ultra 7 155H in WSL:

| Weights | Loaded | Decoding |
| --- | ---: | ---: |
| bf16 (259 MiB) | 56 ms | 43.6 tokens/s |
| f32 (515 MiB) | 58 ms | 26.9 tokens/s |

Decoding is bound by memory bandwidth: every token reads every weight once, so bf16, half the bytes, is faster even
though each weight is widened to f32 as it is read.

The KV cache here is contiguous, allocated for the longest sequence up front: the baseline for L3.

## L3: a paged KV cache

`src/kv.rs`, as vLLM's PagedAttention: one pool of blocks of 16 tokens (every layer's keys and values for those
positions), shared by all sequences. A sequence is a block table; attention reads position p from slot p % 16 of
block table[p / 16]. A sequence holds only the blocks it has filled. `fork` makes a sequence that shares all of
another's blocks (the samples of one prompt): blocks have reference counts, full blocks are never written again, and
the shared, partly filled last block is copied by the first sequence to write into it (copy-on-write). The forward
pass runs on either cache through one interface (`KvStore`).

Checked: the paged cache gives the contiguous cache's logits bit for bit over 40 tokens spanning ten blocks, and
three sequences forked from one prompt each give exactly the logits of a contiguous run of their own tokens, with the
prompt's full block held once (`tests/smollm2.rs`, in CI).

`novalm kv-bench smollm2-135m.nvw`, both caches serving the same requests with identical tokens (one thread, f32 keys
and values: 45 KiB a token):

| Workload | Contiguous | Paged |
| --- | ---: | ---: |
| 12 requests served together, 1,012 tokens (prompts 4–64, outputs 8–96); a contiguous cache reserves the 256-token context allowed, since a request's length is not known when it starts | 135.0 MiB, 31.9 tokens/s | **49.2 MiB** at the peak, 30.6 tokens/s |
| One 200-token prompt, 8 continuations of 24 tokens (the most likely first tokens, then greedy) | 78.8 MiB, 40.3 s: the prompt held and computed 8 times | **19.7 MiB**, **7.95 s**: computed once, forked; 7 blocks copied on write |

The tokens themselves in the first workload take 44.5 MiB: the paged cache holds 10% more (each sequence's last block
is part empty), the contiguous one three times as much. Reading keys through a block table costs about 4% of decoding
speed. Sharing the prompt saves memory and also compute: the prompt is computed once, not once per sample.

## L4: serving within a memory budget

`src/serve.rs`. A token's keys and values take the same bytes in every request, and the weights' bytes are known
when the file is opened, so a budget decides how many KV blocks there are before the first token (`Plan`):

```
novalm plan smollm2-135m.nvw 512MiB
  weights                    256.6 MiB
  a forward pass               0.2 MiB (at 8192 tokens of context)
  keys and values            254.5 MiB: 362 blocks of 16 tokens (45.0 KiB a token), 5792 tokens in all
  sequences at the longest context (8192): 0 at once
```

A request that could not fit even alone is refused when it is submitted, not stopped halfway. The scheduler
(`Engine`) serves the rest one step at a time (a token for every running sequence) without ever holding more blocks
than the plan has, by one of two policies:

- **Reserve**: admit a request only when its worst case (its prompt and every token it may generate) fits beside
  those running. Never preempts.
- **Preempt**: admit a request when its prompt fits now. When a sequence needs a block and none is free, preempt the
  sequence admitted last: free its blocks, queue it again with its tokens, and recompute it when there is room.

Each request's tokens are those it produces alone under either policy: checked with a stand-in model at four budget
sizes, and with SmolLM2-135M in a four-block budget that forces preemption (`tests/smollm2.rs`, in CI).

`novalm serve-bench smollm2-135m.nvw 285MiB`: 16 requests whose worst cases take 80 blocks, in a budget of 40:

| Policy | Steps | Sequences at once | Peak blocks | Preemptions | Time (one thread) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reserve | 148 | 5.1 | 28 of 40 | 0 | 23.5 s |
| Preempt | 114 | 6.9 | 40 of 40 | 12 (563 tokens recomputed) | 34.3 s |

Both gave every request the same 746 tokens. Preempting uses the whole budget and finishes in 23% fewer steps; on
one CPU thread every token costs the same whatever the batch, so its recomputation costs time, while on hardware
that runs a step's sequences together (a GPU) time follows steps. Reserving leaves 30% of the budget unused at its
peak and never wastes work. Which is better is a property of the hardware and the workload, decidable ahead from the
same numbers.

## L5: in Nova

**A C interface**, `include/novalm.h`, and a static library: `nvlm_open`, `nvlm_tokenize`, `nvlm_decode`,
`nvlm_generate` (greedy), `nvlm_embed` (the mean of the final hidden states, unit length), the model's sizes and
`nvlm_budget_tokens` (the tokens of keys and values a budget holds beside the weights). NovaDB's conventions: `NULL`
or -1 on failure with the reason in a per-thread `nvlm_last_error()`, `NULL` arguments are failures, panics are caught
at the boundary. CI builds `tests/c/smoke.c` as C and C++ with gcc, g++ and MSVC and runs it.

**A tiny model** (`src/tiny.rs`, `novalm tiny`): 2 layers, hidden size 32, random weights from a seed, a byte-level
tokenizer. A few hundred KiB, for tests that need a whole model but not a good one, as NovaComp's do.

**In the Nova language**, through NovaComp's `compiler/third_party/NovaLM` submodule, built with NovaDB into one static
library: `lm_open`, `lm_generate`, `lm_embed`, `lm_tokens`, `lm_budget_tokens` and `lm_free`. Retrieval-augmented
generation (NovaComp's `examples/rag.nova`): passages embedded with SmolLM2-135M and stored in NovaDB, the nearest
retrieved for a question, and the model answering with it in front:

```
retrieved: The Eiffel Tower is in Paris. It was finished in 1889 and is 330 metres tall.
answer: 330 metres.
a 1 GiB budget holds 17456 tokens of keys and values
```

`lm_embed` is a decoder's mean hidden state, a simple embedding: it tells a few passages on different subjects apart,
and is not a trained retrieval model.

## L6: rollouts for training

`src/rollout.rs`: the KV cache on the training side of reinforcement learning from a model's own samples (PPO,
GRPO). A training step samples a group per prompt, then scores every sample under the policy and under a frozen
reference model.

- **A group shares its prompt.** The prompt is fed once; each sample is a fork of it (L3's copy-on-write).
- **Waves.** A group that does not fit runs in waves of as many samples as fit at their worst case, keeping the
  prompt. Each sample has its own random stream, so a smaller pool changes the time, not the samples (tested).
- **The trainer's log-probabilities.** Each sampled token carries its log-probability under the model (temperature
  1, f64), whatever temperature drew it. `score` computes the same for given samples, teacher-forced through the
  same cache, and the two agree exactly (tested against a fresh contiguous cache too). They agree because one CPU code
  path does both jobs: the same kernels, in the same order. An RL setup that samples with a separate engine, such as a
  GPU sampler beside a different trainer, does not get this for free and has to correct for the gap; making that case
  exact is an open problem this does not solve.
- **A prefix cache tied to the weights.** `PrefixCache` keeps fed prompts, finds a prompt whole or extends the
  longest cached prompt it begins with, and evicts least recently used entries when the pool needs blocks. After an
  update `invalidate` drops the policy's entries (their keys and values are of the old weights). The reference
  model's never change, so its cache lasts the run.

`novalm rollout-bench smollm2-135m.nvw`: 2 steps x 4 prompts (a 62-token system prompt, then a question) x 4
samples of up to 16 tokens, each scored by the policy and the reference. The comparison feeds every sample with its
prompt from scratch, for sampling and for each score. The update itself is not made (NovaLM has no backward pass);
the policy's cache is invalidated as an update would.

| | Tokens fed | Time | Keys and values |
| --- | ---: | ---: | ---: |
| Plain | 8,232 | 277.9 s | 31.3 MiB for a group in both models |
| Shared prompts, prefix caches | **1,731** | **60.7 s** | **23.9 MiB** at the peak, both pools |

4.8x fewer tokens and 4.6x faster, with the sampler's log-probabilities equal to both scorers'. The policy's cache fed
the system prompt once per step and each question's rest. The reference's fed it once for the run, and found every
prompt again in the second step.

## Later

int8 and int4 weights (grouped), an int8 KV cache, longer contexts (sliding windows), and the budget checked at
compile time inside Nova's `@memory`. The GPU path (`gpu.rs`, `gpu_batch.rs`, `gpu_tp.rs`, running kernels written in
Nova) is measured in NovaQuantum's docs/KERNELS.md: one 135M model at batch 1 and in small batches, with the CPU's
greedy tokens (logits within about 1e-5, not the same bits), and no serving engine measured alongside.

## License

Apache-2.0
