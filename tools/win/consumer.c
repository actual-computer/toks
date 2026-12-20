/* SPDX-License-Identifier: Apache-2.0 */
/*
 * tools/win/consumer.c: the smallest program a consumer of a toks release bundle writes (docs/release.md): the
 * bundle's headers, then libtoks and libtoks_img linked static or through their dlls. tools\win\consumer.cmd builds
 * it against an unpacked toks-<v>-windows-x86_64.zip with clang and with cl and runs every build:
 *
 *     consumer.exe <tokenizer.json>
 *
 * The header's version must be the library's; the tokenizer file loads and encodes; an image config loads from
 * memory and gives a geometry. Plain C that cl compiles as it is.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "toks.h"
#include "toks_img.h"

static const char CFG[] =
    "{\"image_processor_type\": \"SiglipImageProcessor\", \"size\": {\"height\": 16, \"width\": 16},"
    " \"image_mean\": [0.5, 0.5, 0.5], \"image_std\": [0.5, 0.5, 0.5]}";

int main(int argc, char **argv)
{
    toks_ctx *ctx = NULL;
    toks_img_ctx *img = NULL;
    toks_img_geo geo;
    uint32_t ids[64];
    uint64_t bytes;
    int64_t n, rc;
    void *scr;

    if (argc < 2) { fprintf(stderr, "usage: consumer <tokenizer.json>\n"); return 2; }
    if (strcmp(toks_version(), TOKS_VERSION) != 0 || strcmp(toks_img_version(), TOKS_VERSION) != 0) {
        fprintf(stderr, "consumer: toks.h is %s, libtoks %s, libtoks_img %s\n", TOKS_VERSION, toks_version(),
                toks_img_version());
        return 1;
    }
    rc = toks_load(&ctx, argv[1], NULL);
    if (rc != 0) { fprintf(stderr, "consumer: toks_load(%s) = %lld\n", argv[1], (long long)rc); return 1; }
    bytes = toks_scratch_bytes(ctx, 64u, 0u);
    scr = malloc((size_t)bytes);
    if (scr == NULL || toks_scratch_init(ctx, scr, bytes, 0u) != 0) { fprintf(stderr, "consumer: scratch\n"); return 1; }
    n = toks_encode(ctx, "hello world", 11u, 0u, ids, 64u, scr);
    if (n <= 0 || n > 64) { fprintf(stderr, "consumer: toks_encode = %lld\n", (long long)n); return 1; }
    rc = toks_img_load_mem(&img, CFG, sizeof CFG - 1u, NULL);
    if (rc != 0) { fprintf(stderr, "consumer: toks_img_load_mem = %lld\n", (long long)rc); return 1; }
    rc = toks_img_geometry(img, 16u, 16u, &geo);
    if (rc != 0 || geo.tensor_elems != 3u * 16u * 16u) {
        fprintf(stderr, "consumer: toks_img_geometry = %lld, %llu elements\n", (long long)rc,
                (unsigned long long)geo.tensor_elems);
        return 1;
    }
    printf("consumer: toks %s: \"hello world\" -> %lld ids (first %u); toks_img: 16x16 -> %llu elements\n",
           toks_version(), (long long)n, (unsigned)ids[0], (unsigned long long)geo.tensor_elems);
    toks_img_unload(img);
    free(scr);
    toks_unload(ctx);
    return 0;
}
