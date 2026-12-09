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

## Next

| | |
| --- | --- |
| L3 | A paged KV cache: blocks, block tables, prefix sharing with copy-on-write |
| L4 | The cache's size from a memory budget: admission and preemption decided ahead |
| L5 | A C interface and `lm_*` built-ins in Nova; RAG with NovaDB |

## License

Apache-2.0
