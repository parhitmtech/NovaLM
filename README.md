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

## Next

| | |
| --- | --- |
| L2 | The Llama forward pass, the BPE tokenizer and generation, checked against Hugging Face transformers |
| L3 | A paged KV cache: blocks, block tables, prefix sharing with copy-on-write |
| L4 | The cache's size from a memory budget: admission and preemption decided ahead |
| L5 | A C interface and `lm_*` built-ins in Nova; RAG with NovaDB |

## License

Apache-2.0
