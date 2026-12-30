/* SPDX-License-Identifier: Apache-2.0 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include "toks_chat.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void marker_asset(const char *dir, const char *name, const char *json)
{
    char path[1024];
    int n = snprintf(path, sizeof path, "%s/%s", dir, name);
    assert(n > 0 && (size_t)n < sizeof path);
    if (!json) {
        assert(!remove(path));
        return;
    }
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fputs(json, f) >= 0);
    assert(!fclose(f));
}

void test_markers(void)
{
    static const struct { const char *config, *tok, *proc, *source, *expected; } cases[] = {
        {"{\"model_type\":\"gemma3\"}", "{\"boi_token\":{\"content\":\"<start_of_image>\"}}", "{}",
         "a<start_of_image>b", "a\n\n<start_of_image><image_soft_token><image_soft_token><end_of_image>\n\nb"},
        {"{}", "{\"image_token\":\"<|image|>\"}", "{\"processor_class\":\"Gemma4Processor\"}",
         "<|image|>", "<|image><|image|><|image|><image|>"},
        {"{\"model_type\":\"qwen3_5\"}", "{\"extra_special_tokens\":{\"image_token\":\"<|image_pad|>\"}}",
         "{\"processor_class\":\"Qwen3VLProcessor\"}", "<|vision_start|><|image_pad|><|vision_end|>",
         "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"},
        {"{\"model_type\":\"glm4v_moe\"}", "{}", "{\"processor_class\":\"Glm46VProcessor\"}",
         "<|begin_of_image|><|image|><|end_of_image|>", "<|begin_of_image|><|image|><|image|><|end_of_image|>"},
        {"{}", "{\"processor_class\":\"Qwen2VLProcessor\"}", "{}", "<|image_pad|>", "<|image_pad|><|image_pad|>"},
        {"{}", "{\"image_token\":\"<|image|>\"}", "{}", "<|image|>", NULL},
        {"{\"model_type\":\"glm_moe_dsa\"}", "{}", "{}", "<|image|>", NULL},
        {"{}", "{}", "{\"image_processor_type\":\"Qwen2VLImageProcessorFast\"}", "<|image_pad|>", NULL},
        {"{\"model_type\":\"gemma4\"}", "{}", "{\"processor_class\":\"Glm4vProcessor\"}", "<|image|>", NULL},
        {"{\"model_type\":\"qwen2_vl\"}", "{\"extra_special_tokens\":{\"image_token\":\"other\"}}", "{}", "<|image_pad|>", NULL},
        {"{\"model_type\":\"gemma3\"}", "{\"eoi_token\":\"other\"}", "{}", "<start_of_image>", NULL}
    };
    char dir[960];
    const char *tmp = getenv("TMPDIR");
    int len = snprintf(dir, sizeof dir, "%s/toks-markers-XXXXXX", tmp && *tmp ? tmp : ".");
    assert(len > 0 && (size_t)len < sizeof dir && mkdtemp(dir));
    uint64_t count = 2;
    toks_chat_images images = {.counts = &count, .n = 1};
    toks_chat_opts opts = {.images = &images};
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        marker_asset(dir, "config.json", cases[i].config);
        marker_asset(dir, "tokenizer_config.json", cases[i].tok);
        marker_asset(dir, "preprocessor_config.json", cases[i].proc);
        toks_chat *chat = NULL;
        toks_chat_err err;
        uint8_t buf[256];
        assert(!toks_chat_load(&chat, dir, cases[i].source, &err));
        int64_t n = toks_chat_render(chat, "{}", 2, NULL, buf, sizeof buf, &err);
        assert(n == (int64_t)strlen(cases[i].source) && !memcmp(buf, cases[i].source, (size_t)n));
        n = toks_chat_render(chat, "{}", 2, &opts, buf, sizeof buf, &err);
        if (cases[i].expected) {
            assert(n == (int64_t)strlen(cases[i].expected) && !memcmp(buf, cases[i].expected, (size_t)n));
        } else {
            assert(n == TOKS_E_UNSUPPORTED && err.code == n && strstr(err.msg, "image"));
        }
        toks_chat_free(chat);
    }
    marker_asset(dir, "config.json", NULL);
    marker_asset(dir, "tokenizer_config.json", NULL);
    marker_asset(dir, "preprocessor_config.json", NULL);
    assert(!rmdir(dir));
}
