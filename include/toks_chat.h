/* SPDX-License-Identifier: Apache-2.0 */
/*
 * toks_chat.h: chat templates (libtoks_chat). Experimental: the abi is not frozen.
 *
 * A model's chat template (the jinja in tokenizer_config.json / chat_template.jinja) is compiled once and rendered
 * per request, byte for byte as transformers 5.18's apply_chat_template renders it (jinja2 3.1 in an
 * ImmutableSandboxedEnvironment with trim_blocks, lstrip_blocks, loopcontrols, transformers' tojson,
 * raise_exception and strftime_now). A template using a feature outside the supported subset is refused at
 * compile with the feature named; it never renders differently.
 *
 * A request is one json object; its top-level members are the template's variables, as transformers passes them:
 * messages, tools, documents, add_generation_prompt, the special tokens (bos_token, eos_token, ...) and any extra
 * kwargs (enable_thinking, ...). A member that is absent is undefined in the template; a json null is None.
 *
 * Separate archive from libtoks.a; toks_chat_encode links libtoks.a for the ids.
 */
#ifndef TOKS_CHAT_H
#define TOKS_CHAT_H

#include <stdint.h>
#include "toks.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TOKS_CHAT_ABI_MAJOR 0
#define TOKS_CHAT_ABI_MINOR 1

#if defined(_WIN32)
#  define TOKS_CHAT_API
#else
#  define TOKS_CHAT_API __attribute__((visibility("default")))
#endif

/* errors: toks's codes (TOKS_E_FORMAT: template syntax or request json; TOKS_E_UNSUPPORTED: a template feature
 * outside the subset; TOKS_E_CAP; TOKS_E_ARG; TOKS_E_NOMEM) plus the template's own failures at render: */
#define TOKS_CHAT_E_RAISE      (-100)  /* the template called raise_exception(msg): msg is in err */
#define TOKS_CHAT_E_TEMPLATE   (-101)  /* a python error transformers raises too (UndefinedError, TypeError, ...) */

typedef struct toks_chat toks_chat;   /* compiled template; read-only after compile, shareable across threads */

typedef struct toks_chat_err {
    int64_t  code;        /* the code returned */
    uint32_t line;        /* template line (1-based) where known, else 0 */
    char     msg[256];    /* NUL-terminated reason: the feature refused, the syntax error, the raised message */
} toks_chat_err;

/* Optional still-image expansion. Pass one toks_img_geo.n_tokens per image, in prompt order.
 * The checkpoint's processor, not the resize family, determines the strings. Each non-overlapping
 * marker in the rendered bytes becomes prefix + token repeated counts[i] times + suffix. No rescanning.
 * Kimi uses its own placeholder and inserts each expansion as a special-enabled image_prompts segment
 * instead (marker must be NULL; do not also supply image_prompts). Strings are NUL-terminated UTF-8. */
typedef struct toks_chat_images {
    const char *marker, *prefix, *token, *suffix;  /* prefix and suffix may be NULL */
    const uint64_t *counts;
    uint32_t n;                                  /* 0 checks that the request contains no markers */
} toks_chat_images;

typedef struct toks_chat_opts {
    int64_t  now;         /* strftime_now's instant, unix seconds, formatted in UTC; 0: the clock, local time
                             (transformers' datetime.now()) */
    uint32_t flags;       /* 0 */
    const toks_chat_images *images;   /* NULL: template output unchanged */
} toks_chat_opts;

/* Load a checkpoint directory, without weights. NULL selects chat_template.jinja then the embedded
 * default; override_template is NUL-terminated Jinja source. Request fields override token defaults.
 * For automatic image expansion set only images.counts and images.n. Free with toks_chat_free. */
TOKS_CHAT_API int64_t toks_chat_load(toks_chat **out, const char *dir, const char *override_template, toks_chat_err *err);

/* compile a template (utf-8, len bytes). err may be NULL. */
TOKS_CHAT_API int64_t toks_chat_compile(toks_chat **out, const void *tmpl, uint64_t len, toks_chat_err *err);
TOKS_CHAT_API void    toks_chat_free(toks_chat *chat);     /* NULL-safe */

/* native formats: chat formats a model ships as python code, not jinja, ported from that code (src/chat/native.c).
 * DeepSeek's request: {"messages": [...], "thinking_mode": "chat" | "thinking", "drop_thinking": true,
 * "add_default_bos_token": true, "reasoning_effort": ..., "tools": [...]}: encode_messages()'s arguments; tools on a
 * system / developer message as the encoder reads them, or top-level "tools" (put on the leading system message,
 * an empty one inserted when the conversation starts otherwise: the repos' tests' convention).
 * Kimi-K3's request: apply_chat_template()'s arguments: {"messages", "tools", "add_generation_prompt", "thinking",
 * "thinking_effort", "tool_choice", "response_format", "response_schema", "image_prompts"}. Its ids are each
 * segment's own encode (control text with special tokens, all other text with none), as tokenization_kimi.py does. */
#define TOKS_CHAT_DSV32       1u   /* DeepSeek-V3.2: encoding/encoding_dsv32.py */
#define TOKS_CHAT_DSV4        2u   /* DeepSeek-V4 Flash / Pro: encoding/encoding_dsv4.py as released */
#define TOKS_CHAT_DSV4_0731   3u   /* DeepSeek-V4-Flash-0731 / V4-Pro-0813: reasoning_effort low | high | max */
#define TOKS_CHAT_KIMI_K3     4u   /* Kimi-K3 / K3.1: encoding_k3.py + tokenization_kimi.py */
#define TOKS_CHAT_DSV41       5u   /* DeepSeek-V4.1: encoding/encoding.py (an image block is its placeholder text) */
TOKS_CHAT_API int64_t toks_chat_native(toks_chat **out, uint32_t format, toks_chat_err *err);

/* render a request (a json object, len bytes). Returns n >= 0, the rendered length in bytes; out[0 .. min(cap, n))
 * holds its exact prefix (toks_encode's rule; out may be NULL with cap 0). opts and err may be NULL. */
TOKS_CHAT_API int64_t toks_chat_render(const toks_chat *chat, const void *req, uint64_t len,
                                       const toks_chat_opts *opts, uint8_t *out, uint64_t cap, toks_chat_err *err);

/* render, then toks_encode(ctx, rendered, TOKS_NO_POSTPROCESS | flags): transformers' tokenize=True (the
 * template writes the special tokens itself). Returns the id count; ids[0 .. min(cap, n)) the exact prefix. */
TOKS_CHAT_API int64_t toks_chat_encode(const toks_chat *chat, const toks_ctx *ctx, const void *req, uint64_t len,
                                       const toks_chat_opts *opts, uint32_t flags, uint32_t *ids, uint64_t cap,
                                       void *scr, toks_chat_err *err);

#ifdef __cplusplus
}
#endif
#endif /* TOKS_CHAT_H */
