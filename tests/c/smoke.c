/* The C interface from C (and, compiled as C++, from C++), on the tiny model: generate, tokenize and decode, embed,
 * and the budget sizes; and failures reported, not crashes. */
#include "novalm.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

static void expect(int ok, const char *what)
{
    if (!ok)
    {
        fprintf(stderr, "FAILED: %s (last error: %s)\n", what, nvlm_last_error());
        failures++;
    }
}

int main(void)
{
    const char *path = "smoke-tiny.nvw";
    expect(nvlm_write_tiny(path, 5) == 0, "nvlm_write_tiny");
    nvlm *lm = nvlm_open(path);
    expect(lm != NULL, "nvlm_open");

    char a[512], b[512];
    int64_t la = nvlm_generate(lm, "the cat sat on the mat", 16, a, sizeof a);
    int64_t lb = nvlm_generate(lm, "the cat sat on the mat", 16, b, sizeof b);
    expect(la >= 0 && la == lb && strcmp(a, b) == 0, "generation is deterministic");

    uint32_t ids[64];
    int64_t n = nvlm_tokenize(lm, "hello there, world", ids, 64);
    expect(n > 0 && n <= 64, "nvlm_tokenize");
    char text[64];
    expect(nvlm_decode(lm, ids, (uint64_t)n, text, sizeof text) == 18 && strcmp(text, "hello there, world") == 0,
           "decode gives the text back");

    float e[32];
    expect(nvlm_embed(lm, "hello", e, 32) == 32, "nvlm_embed");
    float norm = 0;
    for (int i = 0; i < 32; i++) norm += e[i] * e[i];
    expect(fabsf(norm - 1.0f) < 1e-4f, "an embedding has unit length");

    int64_t per = nvlm_kv_bytes_per_token(lm), weights = nvlm_weight_bytes(lm);
    int64_t tokens = nvlm_budget_tokens(lm, (uint64_t)(weights + 2000000), 16);
    expect(per == 256 && tokens > 0 && tokens * per <= 2000000, "the budget's tokens");
    expect(nvlm_budget_tokens(lm, 100, 16) == -1, "a budget smaller than the weights");

    expect(nvlm_generate(lm, "x", 100000, a, sizeof a) == -1 && strstr(nvlm_last_error(), "context") != NULL,
           "past the context");
    expect(nvlm_open("no-such-model.nvw") == NULL, "a missing file");
    expect(nvlm_hidden_size(NULL) == -1, "a NULL handle");

    nvlm_free(lm);
    nvlm_free(NULL);
    remove(path);
    printf("novalm %s: C smoke test %s\n", nvlm_version(), failures ? "FAILED" : "passed");
    return failures ? 1 : 0;
}
