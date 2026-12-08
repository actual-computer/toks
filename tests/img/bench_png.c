/* SPDX-License-Identifier: Apache-2.0 */
/*
 * bench_png.c: PNG decode and bytes-to-tensor time, per file, for A/B runs of two libtoks_img builds
 * (docs/bench/png.md).
 *
 *   cc -O2 -Iinclude tests/img/bench_png.c build/<os>-<isa>/libtoks_img.a -lm -pthread -o bench_png
 *   taskset -c <cpu> ./bench_png <preprocessor_config.json> <reps> <png>...
 *
 * One line per file: its name, its size, then the median over reps of toks_img_encode_f32 (bytes to the model's
 * tensor, into a caller buffer) and of toks_img_decode (bytes to the decoded raster, freed outside the timer), in
 * milliseconds. Each is run once untimed first. Not part of make test: run it pinned on a lab host and record the
 * load.
 */
#if !defined(_WIN32)
#  define _POSIX_C_SOURCE 200809L
#endif
#include "toks_img.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n)
{
    qsort(v, (size_t)n, sizeof *v, cmp_d);
    return n % 2 != 0 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: bench_png <preprocessor_config.json> <reps> <png>...\n");
        return 2;
    }
    toks_img_ctx *ctx = NULL;
    if (toks_img_load(&ctx, argv[1], NULL) != 0) {
        fprintf(stderr, "bench_png: cannot load %s\n", argv[1]);
        return 1;
    }
    int reps = atoi(argv[2]);
    if (reps < 1 || reps > 1000) {
        reps = 11;
    }
    double *te = (double *)malloc((size_t)reps * sizeof(double));
    double *td = (double *)malloc((size_t)reps * sizeof(double));
    if (te == NULL || td == NULL) {
        return 1;
    }
    for (int i = 3; i < argc; i++) {
        FILE *f = fopen(argv[i], "rb");
        if (f == NULL) {
            fprintf(stderr, "bench_png: cannot open %s\n", argv[i]);
            return 1;
        }
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        rewind(f);
        uint8_t *buf = (uint8_t *)malloc((size_t)n);
        if (buf == NULL || fread(buf, 1, (size_t)n, f) != (size_t)n) {
            return 1;
        }
        fclose(f);
        const char *name = strrchr(argv[i], '/') != NULL ? strrchr(argv[i], '/') + 1 : argv[i];

        toks_img_geo geo;
        int64_t ne = toks_img_encode_f32(ctx, buf, (uint64_t)n, NULL, 0, &geo);
        if (ne <= 0) {
            printf("%s %ld error %lld\n", name, n, (long long)ne);
            free(buf);
            continue;
        }
        float *out = (float *)malloc((size_t)ne * sizeof(float));
        if (out == NULL) {
            return 1;
        }
        int64_t rc = 0;
        for (int r = -1; r < reps && rc >= 0; r++) {
            double t = now_ms();
            rc = toks_img_encode_f32(ctx, buf, (uint64_t)n, out, (uint64_t)ne, &geo);
            t = now_ms() - t;
            if (r >= 0) {
                te[r] = t;
            }
        }
        for (int r = -1; r < reps && rc >= 0; r++) {
            toks_img_raw raw;
            double t = now_ms();
            rc = toks_img_decode(ctx, buf, (uint64_t)n, &raw);
            t = now_ms() - t;
            if (rc == 0) {
                toks_img_raw_free(&raw);
            }
            if (r >= 0) {
                td[r] = t;
            }
        }
        if (rc < 0) {
            printf("%s %ld error %lld\n", name, n, (long long)rc);
        } else {
            printf("%s %ld %.3f %.3f\n", name, n, median(te, reps), median(td, reps));
        }
        free(out);
        free(buf);
    }
    free(te);
    free(td);
    toks_img_unload(ctx);
    return 0;
}
