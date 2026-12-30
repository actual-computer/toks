/* SPDX-License-Identifier: Apache-2.0 */
/* Resolve only known language-side contracts. An image_processor_type, tokenizer class,
 * numeric token id or vocabulary entry alone says nothing about the template's placeholder. */
#include "chat.h"

enum marker_family { UNKNOWN, GEMMA3, GEMMA4, QWEN, GLM };

static val marker_field(val obj, const char *key)
{
    val *v = obj.t == VT_DICT ? d_gets(obj.u.d, key, strlen(key)) : NULL;
    return v ? *v : v_undef();
}

static int marker_eq(val v, const char *s)
{
    return v.t == VT_STR && v.n == strlen(s) && !memcmp(v.u.s, s, v.n);
}

static int marker_class(val v, int processor)
{
    static const struct { const char *name; int family; int processor; } names[] = {
        {"gemma3", GEMMA3, 0}, {"gemma4", GEMMA4, 0},
        {"qwen2_vl", QWEN, 0}, {"qwen2_5_vl", QWEN, 0}, {"qwen3_vl", QWEN, 0},
        {"qwen3_vl_moe", QWEN, 0}, {"qwen3_5", QWEN, 0}, {"qwen3_5_moe", QWEN, 0},
        {"glm4v", GLM, 0}, {"glm4v_moe", GLM, 0},
        {"Gemma3Processor", GEMMA3, 1}, {"Gemma4Processor", GEMMA4, 1},
        {"Qwen2VLProcessor", QWEN, 1}, {"Qwen2_5_VLProcessor", QWEN, 1}, {"Qwen3VLProcessor", QWEN, 1},
        {"Glm4vProcessor", GLM, 1}, {"Glm46VProcessor", GLM, 1}
    };
    if (v.t == VT_UNDEF || v.t == VT_NONE) return UNKNOWN;
    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        if (names[i].processor == processor && marker_eq(v, names[i].name)) return names[i].family;
    return -1;
}

static val marker_token(val obj, const char *key)
{
    val v = marker_field(obj, key);
    if (v.t != VT_DICT) return v;
    val content = marker_field(v, "content");
    return content.t == VT_STR ? content : v_none();
}

int64_t chat_markers(toks_chat_images *out, val config, val tokenizer, val processor, toks_chat_err *err)
{
    /* Gemma 3 emits the begin token; Gemma 4 emits the soft token itself. Qwen and GLM
     * templates supply both delimiters already. All strings outlive the metadata arena. */
    static const toks_chat_images spec[] = {
        [GEMMA3] = {"<start_of_image>", "\n\n<start_of_image>", "<image_soft_token>", "<end_of_image>\n\n", NULL, 0},
        [GEMMA4] = {"<|image|>", "<|image>", "<|image|>", "<image|>", NULL, 0},
        [QWEN] = {"<|image_pad|>", NULL, "<|image_pad|>", NULL, NULL, 0},
        [GLM] = {"<|image|>", NULL, "<|image|>", NULL, NULL, 0}
    };
    val ids[] = {marker_field(config, "model_type"), marker_field(processor, "processor_class"),
                 marker_field(tokenizer, "processor_class")};
    val sources[] = {tokenizer, marker_field(tokenizer, "extra_special_tokens"),
                     marker_field(tokenizer, "model_specific_special_tokens"), processor, config};
    int family = UNKNOWN;
    *out = (toks_chat_images){0};
    if (err) *err = (toks_chat_err){0};
    for (size_t i = 0; i < sizeof ids / sizeof ids[0]; i++) {
        int f = marker_class(ids[i], i != 0);
        if (f < 0 || (f && family && f != family)) goto unsupported;
        if (f) family = f;
    }
    if (!family) goto unsupported;
    for (size_t i = 0; i < sizeof sources / sizeof sources[0]; i++) {
        val image = marker_token(sources[i], "image_token");
        if (image.t != VT_UNDEF && !marker_eq(image, spec[family].token)) goto unsupported;
        if (family == GEMMA3 || family == GEMMA4) {
            val begin = marker_token(sources[i], "boi_token"), end = marker_token(sources[i], "eoi_token");
            if (begin.t != VT_UNDEF && !marker_eq(begin, family == GEMMA3 ? "<start_of_image>" : "<|image>"))
                goto unsupported;
            if (end.t != VT_UNDEF && !marker_eq(end, family == GEMMA3 ? "<end_of_image>" : "<image|>"))
                goto unsupported;
        }
    }
    *out = spec[family];
    return 0;
unsupported:
    if (err) {
        err->code = TOKS_E_UNSUPPORTED;
        strcpy(err->msg, "unsupported or inconsistent checkpoint image markers; supply explicit image strings");
    }
    return TOKS_E_UNSUPPORTED;
}
