/* SPDX-License-Identifier: Apache-2.0 */
/* chat_run: render a request through a template (libtoks_chat), for parity checks and timing.
 *
 *   chat_run <template.jinja> <in.json> [--bench secs] [--now unix] [--tok tokenizer.json]
 *
 * <template.jinja> may name a native format instead: @dsv32 @dsv4 @dsv4_0731 @k3 @k31 @dsv41 (toks_chat_native).
 * --tok: toks_chat_encode instead of toks_chat_render: prints the ids as a json list (and times that call).
 * in.json: {"vars": {...template variables...}, "now": unix} (tools/bench/chat_ref.py's golden input) or a bare
 * object of variables. Prints the render to stdout; with --bench, the median us per render on stderr as
 * "CHAT us=<median> n=<bytes>". --cold N: N times toks_chat_compile + the first render + toks_chat_free, medians
 * on stderr as "COLD compile_us=<..> first_render_us=<..>" (what a server pays the first time it sees a template).
 * --locale NAME: setlocale(LC_ALL, NAME) first, as a host might (output must not change). Errors: "ERR <code> <msg>" on
 * stderr, exit 2. */
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "toks_chat.h"

static unsigned char *slurp(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END);
    long l = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc((size_t)l + 1);
    if (fread(b, 1, (size_t)l, f) != (size_t)l) { perror(p); exit(1); }
    fclose(f);
    b[l] = 0;
    *n = (size_t)l;
    return b;
}

/* the "vars" member of {"vars": {...}, "now": N} by brace matching (a tool, not a parser); else the whole input */
static const unsigned char *vars_of(const unsigned char *s, size_t n, size_t *vn, long long *now)
{
    const char *k = strstr((const char *)s, "\"vars\":");
    const char *t = strstr((const char *)s, "\"now\":");
    if (t) *now = atoll(t + 6);
    if (!k) { *vn = n; return s; }
    const unsigned char *p = (const unsigned char *)k + 7;
    while (*p == ' ') p++;
    const unsigned char *st = p;
    int depth = 0, instr = 0;
    for (; p < s + n; p++) {
        if (instr) { if (*p == '\\') p++; else if (*p == '"') instr = 0; continue; }
        if (*p == '"') instr = 1;
        else if (*p == '{' || *p == '[') depth++;
        else if (*p == '}' || *p == ']') { if (--depth == 0) { p++; break; } }
    }
    *vn = (size_t)(p - st);
    return st;
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}
static int dcmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: chat_run <template|directory> <in.json> [--checkpoint] [--bench secs] [--now unix]\n"); return 1; }
    double bench = 0;
    int cold = 0, checkpoint = 0;
    long long now = 0, now_cli = -1;
    const char *tok = NULL;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atof(argv[++i]);
        else if (!strcmp(argv[i], "--now") && i + 1 < argc) now_cli = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--checkpoint")) checkpoint = 1;
        else if (!strcmp(argv[i], "--tok") && i + 1 < argc) tok = argv[++i];
        else if (!strcmp(argv[i], "--cold") && i + 1 < argc) cold = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--locale") && i + 1 < argc) {
            if (!setlocale(LC_ALL, argv[++i])) { fprintf(stderr, "ERR locale %s not available\n", argv[i]); return 1; }
        }
    }
    size_t tn = 0, in_n, vn;
    static const char *const natives[] = {"", "@dsv32", "@dsv4", "@dsv4_0731", "@k3", "@dsv41"};
    uint32_t native = !strcmp(argv[1], "@k31") ? TOKS_CHAT_KIMI_K3 : 0;
    for (uint32_t i = 1; i < 6; i++) if (!strcmp(argv[1], natives[i])) native = i;
    if (checkpoint && (cold || native)) return 1;
    unsigned char *tmpl = (native || checkpoint) ? (unsigned char *)"" : slurp(argv[1], &tn), *in = slurp(argv[2], &in_n);
    const unsigned char *vars = vars_of(in, in_n, &vn, &now);
    if (now_cli >= 0) now = now_cli;                            /* the command line wins over the file */
    toks_chat *c;
    toks_chat_err err;
    if (cold > 0 && !native) {
        double *cs = malloc(sizeof(double) * (size_t)cold), *rs = malloc(sizeof(double) * (size_t)cold);
        unsigned char *ob = malloc(1u << 20);
        toks_chat_opts co = {now, 0, NULL};
        for (int i = 0; i < cold; i++) {
            double a = now_us();
            if (toks_chat_compile(&c, tmpl, tn, &err)) { fprintf(stderr, "ERR %s\n", err.msg); return 2; }
            double b = now_us();
            toks_chat_render(c, vars, vn, &co, ob, 1u << 20, &err);
            double d = now_us();
            toks_chat_free(c);
            cs[i] = b - a;
            rs[i] = d - b;
        }
        qsort(cs, (size_t)cold, sizeof *cs, dcmp);
        qsort(rs, (size_t)cold, sizeof *rs, dcmp);
        fprintf(stderr, "COLD compile_us=%.2f first_render_us=%.2f\n", cs[cold / 2], rs[cold / 2]);
    }
    int64_t rc = checkpoint ? toks_chat_load(&c, argv[1], NULL, &err) :
                 native ? toks_chat_native(&c, native, &err) : toks_chat_compile(&c, tmpl, tn, &err);
    if (rc) { fprintf(stderr, "ERR %lld %s\n", (long long)rc, err.msg); return 2; }
    toks_chat_opts o = {now, 0, NULL};
    if (tok) {
        toks_ctx *ctx;
        if (toks_load(&ctx, tok, NULL) != 0) { fprintf(stderr, "ERR cannot load %s\n", tok); return 2; }
        uint64_t sb = toks_scratch_bytes(ctx, 1u << 20, 0);
        void *scr = malloc((size_t)sb);
        if (toks_scratch_init(ctx, scr, sb, 0) < 0) { fprintf(stderr, "ERR scratch\n"); return 2; }
        int64_t k = toks_chat_encode(c, ctx, vars, vn, &o, 0, NULL, 0, scr, &err);
        if (k < 0) { fprintf(stderr, "ERR %lld %s\n", (long long)k, err.msg); return 2; }
        uint32_t *ids = malloc((size_t)k * 4 + 4);
        toks_chat_encode(c, ctx, vars, vn, &o, 0, ids, (uint64_t)k, scr, &err);
        printf("[");
        for (int64_t i = 0; i < k; i++) printf(i ? ", %u" : "%u", ids[i]);
        printf("]");
        if (bench > 0) {
            double samples[4096];
            int ns = 0;
            double t_end = now_us() + bench * 1e6;
            while ((now_us() < t_end || ns < 5) && ns < 4096) {
                double a = now_us();
                for (int i = 0; i < 20; i++) toks_chat_encode(c, ctx, vars, vn, &o, 0, ids, (uint64_t)k, scr, &err);
                samples[ns++] = (now_us() - a) / 20;
            }
            qsort(samples, (size_t)ns, sizeof *samples, dcmp);
            fprintf(stderr, "CHAT us=%.3f n=%lld\n", samples[ns / 2], (long long)k);
        }
        toks_chat_free(c);
        toks_unload(ctx);
        return 0;
    }
    int64_t n = toks_chat_render(c, vars, vn, &o, NULL, 0, &err);
    if (n < 0) { fprintf(stderr, "ERR %lld %s\n", (long long)n, err.msg); return 2; }
    unsigned char *out = malloc((size_t)n + 1);
    toks_chat_render(c, vars, vn, &o, out, (uint64_t)n, &err);
    fwrite(out, 1, (size_t)n, stdout);
    if (bench > 0) {
        double samples[4096];
        int ns = 0;
        double t_end = now_us() + bench * 1e6;
        int batch = 1;
        double t0 = now_us();
        for (int i = 0; i < 20; i++) toks_chat_render(c, vars, vn, &o, out, (uint64_t)n, &err);
        double per = (now_us() - t0) / 20;
        batch = per > 0 ? (int)(2000.0 / per) + 1 : 100;
        while ((now_us() < t_end || ns < 5) && ns < 4096) {
            double a = now_us();
            for (int i = 0; i < batch; i++) toks_chat_render(c, vars, vn, &o, out, (uint64_t)n, &err);
            samples[ns++] = (now_us() - a) / batch;
        }
        qsort(samples, (size_t)ns, sizeof *samples, dcmp);
        fprintf(stderr, "CHAT us=%.3f n=%lld\n", samples[ns / 2], (long long)n);
    }
    toks_chat_free(c);
    return 0;
}
