/* Offline integration test driven by encode_matrix.py. The oracle is literal
 * text, not the output of the renderer under test. */
#include "toks_chat.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char tmpl[] = "{% for m in messages %}{{ m.role }}: {{ m.content }}{{ '\\n' }}{% endfor %}"
                           "{% if add_generation_prompt %}assistant: {% endif %}";
static const char request[] =
    "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello 世界! e\\u0301 🐈\\u0000x\"},"
    "{\"role\":\"assistant\",\"content\":\"<|endoftext|> <s> [MASK] <|im_end|>\"}],"
    "\"add_generation_prompt\":true}";
static const char text[] = "user: Hello 世界! e\xcc\x81 🐈\0x\n"
                           "assistant: <|endoftext|> <s> [MASK] <|im_end|>\nassistant: ";
static const char *name;
static size_t cases, calls;

static void check(const toks_chat *chat, const toks_ctx *ctx, void *scr, const char *req,
                  const char *expected, size_t len, uint32_t flags) {
    uint32_t direct = flags | TOKS_NO_POSTPROCESS;
    int64_t n = toks_encode(ctx, expected, len, direct, NULL, 0, scr);
    if (n < 0 || (uint64_t)n > SIZE_MAX / sizeof(uint32_t) - 2) {
        fprintf(stderr, "%s: direct sizing flags=%u: %" PRId64 "\n", name, flags, n);
        exit(1);
    }
    size_t count = (size_t)n;
    uint32_t *want = malloc((count + 1) * sizeof *want);
    uint32_t *got = malloc((count + 2) * sizeof *got);
    if (!want || !got || toks_encode(ctx, expected, len, direct, want, count, scr) != n) {
        fprintf(stderr, "%s: direct encode failed flags=%u\n", name, flags);
        exit(1);
    }
    /* NULL sizing, every truncated prefix, exact fit and one spare slot. */
    for (size_t cap = 0; cap <= count + 1; cap++) {
        toks_chat_err err = {0};
        memset(got, 0xff, (cap + 1) * sizeof *got);
        int64_t rc = toks_chat_encode(chat, ctx, req, strlen(req), NULL, flags,
                                      cap ? got : NULL, cap, scr, &err);
        size_t prefix = cap < count ? cap : count;
        if (rc != n || err.code || got[cap] != UINT32_MAX || memcmp(got, want, prefix * sizeof *got)) {
            fprintf(stderr, "%s: len=%zu flags=%u cap=%zu expected=%zu got=%" PRId64
                            " guard=%u %s\n", name, len, flags, cap, count, rc, got[cap], err.msg);
            exit(1);
        }
        calls++;
    }
    free(got);
    free(want);
    cases++;
}

int main(int argc, char **argv) {
    if (argc < 4 || (argc - 1) % 3) return 2;
    toks_chat *chat = NULL;
    toks_chat_err err = {0};
    if (toks_chat_compile(&chat, tmpl, sizeof tmpl - 1, &err)) {
        fprintf(stderr, "compile: %s\n", err.msg);
        return 1;
    }
    uint8_t rendered[sizeof text];
    if (toks_chat_render(chat, request, sizeof request - 1, NULL, rendered, sizeof rendered, &err) != sizeof text - 1 ||
        memcmp(rendered, text, sizeof text - 1)) {
        fprintf(stderr, "literal render mismatch: %s\n", err.msg);
        return 1;
    }
    int loaded = 0, refused = 0;
    for (int i = 1; i < argc; i += 3) {
        name = argv[i + 1];
        toks_ctx *ctx = NULL;
        int64_t rc = toks_load(&ctx, argv[i + 2], NULL);
        int negative = !strcmp(argv[i], "refuse");
        if (negative && rc == TOKS_E_UNSUPPORTED) {
            refused++;
            continue;
        }
        if (negative || rc) {
            fprintf(stderr, "%s: expected %s, load returned %" PRId64 "\n", name, argv[i], rc);
            return 1;
        }
        uint64_t bytes = toks_scratch_bytes(ctx, sizeof text - 1, 0);
        void *scr = malloc((size_t)bytes);
        if (!scr || toks_scratch_init(ctx, scr, bytes, 0)) {
            fprintf(stderr, "%s: scratch initialization failed\n", name);
            return 1;
        }
        const uint32_t mask = TOKS_NO_POSTPROCESS | TOKS_CONTINUATION | TOKS_NO_TRUNCATE | TOKS_NO_PAD;
        for (uint32_t f = mask;; f = (f - 1) & mask) {
            for (uint32_t mode = TOKS_ADDED_ALL; mode <= TOKS_ADDED_NONE; mode++) {
                check(chat, ctx, scr, request, text, sizeof text - 1, f | mode);
                check(chat, ctx, scr, "{\"messages\":[]}", "", 0, f | mode);
            }
            if (!f) break;
        }
        free(scr);
        toks_unload(ctx);
        loaded++;
    }
    toks_chat_free(chat);
    printf("chat encode: %d contexts, %d expected refusals, %zu cases, %zu calls\n",
           loaded, refused, cases, calls);
    return loaded ? 0 : 1;
}
