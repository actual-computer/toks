/* SPDX-License-Identifier: Apache-2.0 */
/* Pass additional processor config paths to exercise the same bridge on a fixture collection. */
#include "toks_chat.h"
#include "toks_chat_img.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "test_chat_images:%d: %s\n", __LINE__, #x); exit(1); } } while (0)

static void geometry(const char *path, int pinned)
{
    toks_img_ctx *ctx = NULL;
    toks_img_geo a, b;
    CHECK(toks_img_load(&ctx, path, NULL) == 0);
    CHECK(toks_img_geometry(ctx, 64, 48, &a) == 0);
    CHECK(toks_img_geometry(ctx, 280, 168, &b) == 0);
    toks_img_unload(ctx);
    if (pinned) CHECK(a.n_tokens == 4 && b.n_tokens == 60);
    uint64_t counts[] = {a.n_tokens, b.n_tokens};
    const char *pad = "<|image_pad|>";
    toks_chat_images im = {pad, "[", pad, "]", counts, 2};
    toks_chat_opts opts = {0, 0, &im};
    const char *tmpl = "{{ image }}{{ image }}!";
    const char *req = "{\"image\":\"<|image_pad|>\"}";
    toks_chat *c = NULL;
    toks_chat_err err;
    CHECK(!toks_chat_compile(&c, tmpl, strlen(tmpl), &err));
    size_t n = 5 + (size_t)(counts[0] + counts[1]) * strlen(pad);
    uint8_t *out = malloc(n + 1);
    CHECK(out);
    size_t caps[] = {0, 9, n};
    for (int k = 0; k < 3; k++) {
        size_t cap = caps[k];
        out[cap] = 42;
        CHECK(toks_chat_render(c, req, strlen(req), &opts, cap ? out : NULL, cap, &err) == (int64_t)n);
        CHECK(out[cap] == 42);
        if (cap) CHECK(!memcmp(out, "[<|image_", 9));
    }
    size_t p = 0;
    for (int i = 0; i < 2; i++) {
        CHECK(out[p++] == '[');
        for (uint64_t j = 0; j < counts[i]; j++, p += strlen(pad)) CHECK(!memcmp(out + p, pad, strlen(pad)));
        CHECK(out[p++] == ']');
    }
    CHECK(p + 1 == n && out[p] == '!');
    free(out);
    im.n = 1;
    CHECK(toks_chat_render(c, req, strlen(req), &opts, NULL, 0, &err) == TOKS_E_ARG);
    im.n = 2;
    im.marker = "absent";
    CHECK(toks_chat_render(c, req, strlen(req), &opts, NULL, 0, &err) == TOKS_E_ARG);
    im.marker = pad;
    counts[1] = UINT64_MAX;
    CHECK(toks_chat_render(c, req, strlen(req), &opts, NULL, 0, NULL) == TOKS_E_LIMIT);
    counts[1] = 0;
    CHECK(toks_chat_render(c, req, strlen(req), &opts, NULL, 0, NULL) == TOKS_E_ARG);
    im.token = "";
    CHECK(toks_chat_render(c, req, strlen(req), &opts, NULL, 0, &err) == TOKS_E_ARG && err.code == TOKS_E_ARG);
    toks_chat_free(c);
    printf("chat images: %s: %llu + %llu tokens OK\n", path, (unsigned long long)a.n_tokens, (unsigned long long)b.n_tokens);
}

/* Transformers 5.18 and tokenizers 0.23.2 on the small checkpoint, including a 64x48 black PNG. */
static void checkpoint_ids(void)
{
    const char *dir = "tests/data/chat/checkpoint";
    toks_ctx *ctx = NULL;
    toks_chat *chat = NULL;
    toks_img_ctx *img = NULL;
    static const uint8_t png[] = {
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
        0, 0, 0, 64, 0, 0, 0, 48, 8, 0, 0, 0, 0, 132, 32, 35,
        195, 0, 0, 0, 26, 73, 68, 65, 84, 120, 156, 237, 193, 129, 0, 0,
        0, 0, 195, 160, 249, 83, 95, 224, 8, 85, 1, 0, 0, 124, 3, 12,
        48, 0, 1, 20, 155, 48, 217, 0, 0, 0, 0, 73, 69, 78, 68, 174,
        66, 96, 130,
    };
    CHECK(!toks_load(&ctx, dir, NULL));
    CHECK(!toks_img_load(&img, dir, NULL));
    CHECK(!toks_chat_load(&chat, dir, NULL, NULL));
    toks_chat_image input = {png, sizeof png};
    uint64_t count;
    toks_chat_images im;
    CHECK(!toks_chat_inspect_images(&im, img, &input, 1, &count));
    CHECK(count == 4);
    toks_chat_opts opts = {0, 0, &im};
    uint64_t bytes = toks_scratch_bytes(ctx, 256, 0);
    void *scr = malloc((size_t)bytes);
    CHECK(scr && !toks_scratch_init(ctx, scr, bytes, 0));
    static const struct {
        const char *req, *text;
        uint32_t ids[8];
        size_t n;
    } cases[] = {
        {"{\"messages\":[{\"content\":[{\"type\":\"text\",\"text\":\"A\"}]}]}", "<s>A</s>", {1,6,2}, 3},
        {"{\"messages\":[{\"content\":[]}],\"tools\":[{\"function\":{\"name\":\"B\"}}]}", "<s>B</s>", {1,7,2}, 3},
        {"{\"messages\":[{\"content\":[{\"type\":\"image\"}]}]}",
         "<s><|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|></s>",
         {1,3,4,4,4,4,5,2}, 8},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        uint8_t out[256];
        uint32_t ids[8];
        const char *req = cases[i].req;
        const toks_chat_opts *o = i == 2 ? &opts : NULL;
        int64_t n = toks_chat_render(chat, req, strlen(req), o, out, sizeof out, NULL);
        CHECK(n == (int64_t)strlen(cases[i].text) && !memcmp(out, cases[i].text, (size_t)n));
        n = toks_chat_encode(chat, ctx, req, strlen(req), o, 0, ids, 8, scr, NULL);
        CHECK(n == (int64_t)cases[i].n && !memcmp(ids, cases[i].ids, cases[i].n * sizeof *ids));
    }
    free(scr);
    toks_chat_free(chat);
    toks_img_unload(img);
    toks_unload(ctx);
}

/* tokenizers 0.23.2, encode(prefix + token * count + suffix, add_special_tokens=False)
 * on the pinned tokenizer.json files. Gemma 3 surrounds the sequence with two newlines on either side. */
static void image_ids(void)
{
    static const struct {
        const char *file, *prefix, *token, *suffix;
        uint64_t count;
        uint32_t begin, pad, end, newline;
    } cases[] = {
        {"gemma3", "\n\n<start_of_image>", "<image_soft_token>", "<end_of_image>\n\n", 256, 255999, 262144, 256000, 108},
        {"gemma4", "<|image>", "<|image|>", "<image|>", 266, 255999, 258880, 258882, 0},
        {"glm53", "<|begin_of_image|>", "<|image|>", "<|end_of_image|>", 20, 154830, 154854, 154831, 0},
        {"qwen38", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>", 70, 248053, 248056, 248054, 0},
    };
    const char *dir = getenv("TOKS_TOKENIZER_CACHE"), *home = getenv("HOME");
    if (!home) home = getenv("USERPROFILE");
    toks_chat *c = NULL;
    CHECK(!toks_chat_compile(&c, "<image>", 7, NULL));
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char path[1024];
        if (dir && *dir) snprintf(path, sizeof path, "%s/%s", dir, cases[i].file);
        else snprintf(path, sizeof path, "%s/.cache/toks/tokenizers/%s", home ? home : ".", cases[i].file);
        toks_ctx *ctx = NULL;
        int64_t rc = toks_load(&ctx, path, NULL);
        if (rc == TOKS_E_OPEN) { printf("chat images: SKIP %s ids (not cached)\n", cases[i].file); continue; }
        CHECK(rc == 0);
        uint64_t bytes = toks_scratch_bytes(ctx, 8192, 0);
        void *scr = malloc((size_t)bytes);
        CHECK(scr && !toks_scratch_init(ctx, scr, bytes, 0));
        toks_chat_images im = {"<image>", cases[i].prefix, cases[i].token, cases[i].suffix, &cases[i].count, 1};
        toks_chat_opts opts = {0, 0, &im};
        uint32_t ids[300];
        int64_t n = toks_chat_encode(c, ctx, "{}", 2, &opts, 0, ids, 300, scr, NULL);
        CHECK(n == (int64_t)cases[i].count + (cases[i].newline ? 4 : 2));
        size_t j = 0;
        if (cases[i].newline) CHECK(ids[j++] == cases[i].newline);
        CHECK(ids[j++] == cases[i].begin);
        for (uint64_t k = 0; k < cases[i].count; k++) CHECK(ids[j++] == cases[i].pad);
        CHECK(ids[j++] == cases[i].end);
        if (cases[i].newline) CHECK(ids[j++] == cases[i].newline);
        free(scr);
        toks_unload(ctx);
    }
    toks_chat_free(c);
}

static void kimi(void)
{
    const char req[] = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\"}]}]";
    char plain[256], explicit_req[256];
    snprintf(plain, sizeof plain, "%s}", req);
    snprintf(explicit_req, sizeof explicit_req, "%s,\"image_prompts\":[\"<xx>\"]}", req);
    uint64_t count = 2;
    toks_chat_images im = {NULL, "<", "x", ">", &count, 1};
    toks_chat_opts opts = {0, 0, &im};
    toks_chat *c = NULL;
    uint8_t a[4096], b[4096];
    CHECK(!toks_chat_native(&c, TOKS_CHAT_KIMI_K3, NULL));
    int64_t n = toks_chat_render(c, plain, strlen(plain), &opts, a, sizeof a, NULL);
    CHECK(n > 0 && n <= (int64_t)sizeof a);
    CHECK(toks_chat_render(c, explicit_req, strlen(explicit_req), NULL, b, sizeof b, NULL) == n);
    CHECK(!memcmp(a, b, (size_t)n));
    CHECK(toks_chat_render(c, explicit_req, strlen(explicit_req), &opts, b, sizeof b, NULL) == TOKS_E_ARG);
    toks_chat_free(c);
}

int main(int argc, char **argv)
{
    geometry("tests/img/fixtures/qwen25vl.json", 1);
    for (int i = 1; i < argc; i++) geometry(argv[i], 0);
    checkpoint_ids();
    image_ids();
    kimi();
    return 0;
}
