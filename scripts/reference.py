"""The numbers NovaLM's inference is checked against: Hugging Face transformers running the same model, in float32.

    python scripts/reference.py MODEL_DIR tests/fixtures/smollm2-135m.json

MODEL_DIR holds config.json, tokenizer.json and model.safetensors (novalm fetch). Needs torch and transformers. For
each string, its token ids; for each prompt, the most likely next token at every position (teacher-forced), the
20 largest logits at the last position, and 24 greedy tokens. The weights are bf16 converted to float32 exactly, so
NovaLM and transformers differ only in the order of their sums.
"""

import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STRINGS = [
    "Hello world!",
    "Hello world!  It's 2024; pi is 3.14159, naïve café 東京\n\tTabs  and   spaces   ",
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
    "   leading spaces, trailing newline\n",
    "I'm sure they'll say we've done it, haven't we? 1,000,000 + 42 = 1000042",
    "fn main() {\n    println!(\"{}\", x[0] * 2);\n}\n",
    "😀 emoji, Ελληνικά, العربية, हिन्दी",
]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Once upon a time, there was a",
]


def main(model_dir: str, out: str) -> None:
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    model.eval()

    fixture = {
        "model": "HuggingFaceTB/SmolLM2-135M",
        "torch": torch.__version__,
        "strings": [{"text": s, "ids": tokenizer.encode(s, add_special_tokens=False)} for s in STRINGS],
        "prompts": [],
    }
    with torch.no_grad():
        for p in PROMPTS:
            ids = tokenizer.encode(p, add_special_tokens=False)
            logits = model(torch.tensor([ids])).logits[0]  # [positions, vocab]
            top = torch.topk(logits[-1], 20)
            greedy = model.generate(
                torch.tensor([ids]), max_new_tokens=24, do_sample=False, pad_token_id=tokenizer.eos_token_id
            )[0, len(ids):]
            fixture["prompts"].append(
                {
                    "text": p,
                    "ids": ids,
                    "argmax": logits.argmax(-1).tolist(),
                    "top_ids": top.indices.tolist(),
                    "top_logits": [round(v, 5) for v in top.values.tolist()],
                    "greedy": greedy.tolist(),
                    "greedy_text": tokenizer.decode(greedy),
                }
            )
    with open(out, "w", encoding="utf-8") as f:
        json.dump(fixture, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
