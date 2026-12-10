/* NovaLM's C interface: a language model (Llama architecture) from a Nova weights file (.nvw), from C and C++. Link
 * the static library the crate builds (libnovalm.a, or novalm.lib on Windows), with, on Linux, -lpthread -ldl -lm.
 * Apache-2.0.
 *
 * Conventions, the same as NovaDB's:
 *   - A constructor returns NULL on failure; a function returning a count or a size returns -1, and
 *     nvlm_last_error() says why (a message kept per thread).
 *   - A NULL argument is a failure, never a crash; a panic inside NovaLM never unwinds into C.
 *   - A function that writes text, ids or numbers returns how many it has, writes as many as fit in the buffer, and
 *     ends text with a NUL when there is room: call it with a small buffer, then with one of the size returned.
 *   - One handle is used from one thread at a time.
 *
 *   nvlm *lm = nvlm_open("smollm2-135m.nvw");
 *   char text[4096];
 *   int64_t n = nvlm_generate(lm, "Once upon a time", 64, text, sizeof text);
 *   if (n < 0) fprintf(stderr, "%s\n", nvlm_last_error());
 *   nvlm_free(lm);
 */
#ifndef NOVALM_H
#define NOVALM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Nvlm nvlm;

/* The model in a weights file (.nvw, UTF-8 path), mapped, with its tokenizer */
nvlm *nvlm_open(const char *path);

/* The text's token ids into ids (capacity of them); how many there are */
int64_t nvlm_tokenize(const nvlm *lm, const char *text, uint32_t *ids, uint64_t capacity);

/* The text of n ids into out (capacity bytes, NUL-terminated); its length in bytes */
int64_t nvlm_decode(const nvlm *lm, const uint32_t *ids, uint64_t n, char *out, uint64_t capacity);

/* Greedy generation: up to max_tokens after the prompt, stopping at the end of sequence; their text into out */
int64_t nvlm_generate(const nvlm *lm, const char *prompt, uint32_t max_tokens, char *out, uint64_t capacity);

/* The text's embedding (mean of its final hidden states, unit length) into out (capacity floats); its length */
int64_t nvlm_embed(const nvlm *lm, const char *text, float *out, uint64_t capacity);

/* The model's shape and sizes: hidden size, longest context, bytes of weights, bytes of keys and values a token */
int64_t nvlm_hidden_size(const nvlm *lm);
int64_t nvlm_context(const nvlm *lm);
int64_t nvlm_weight_bytes(const nvlm *lm);
int64_t nvlm_kv_bytes_per_token(const nvlm *lm);

/* The tokens of keys and values a budget of budget bytes holds beside the weights, in blocks of block_tokens; -1
 * when it holds none */
int64_t nvlm_budget_tokens(const nvlm *lm, uint64_t budget, uint32_t block_tokens);

/* Writes a tiny random model (2 layers, hidden size 32) to path, for tests: 0, or -1 */
int32_t nvlm_write_tiny(const char *path, uint64_t seed);

/* Frees a model, and unmaps its file. NULL does nothing. */
void nvlm_free(nvlm *lm);

/* Why the last failing call on this thread failed; valid until the next NovaLM call on this thread */
const char *nvlm_last_error(void);

/* The library's version */
const char *nvlm_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NOVALM_H */
