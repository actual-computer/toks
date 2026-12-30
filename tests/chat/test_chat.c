/*
 * test_chat.c: libtoks_chat (include/toks_chat.h) on every platform, from the source root:
 *  - tests/data/chat/suite.txt (tools/bench/chat_fixtures.py): the jinja semantics suite, each case's render (or
 *    refusal) against jinja2 3.1.6's, and native-format requests against the model repos' own encoders: text, and
 *    the ids too when the format's tokenizer file is in the cache tools/ci/fetch_tokenizers.py fills
 *    ($TOKS_TOKENIZER_CACHE: dsv32, dsv4, dsv41flash; $TOKS_KIMI_DIR / $TOKS_KIMI31_DIR: tiktoken.model).
 *    Expected renders and ids are sha256 there.
 *  - regressions: inputs that once read or wrote out of bounds, returned the wrong code, or depended on the host's
 *    locale.
 * Absent tokenizer files print SKIP and fail nothing.
 */
#include <locale.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "toks_chat.h"

void toks_sha256(const uint8_t *data, uint64_t len, uint8_t out[32]);   /* libtoks (src/core/core.h) */

static int failures;
static long checks;

#define CHECK(cond, ...) do { checks++; if (!(cond)) { failures++; if (failures < 40) { \
    fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } } } while (0)

static void hex(const uint8_t d[32], char out[65])
{
    for (int i = 0; i < 32; i++) snprintf(out + 2 * i, 3, "%02x", d[i]);
}
static void sha_hex(const void *p, uint64_t n, char out[65])
{
    uint8_t d[32];
    toks_sha256((const uint8_t *)p, n, d);
    hex(d, out);
}

/* render: the text (malloc'd, NUL-terminated) or NULL with *rc the code */
static char *render(const toks_chat *c, const char *req, size_t rn, int64_t now, int64_t *rc, size_t *n,
                    toks_chat_err *err)
{
    toks_chat_opts o = {now, 0, NULL};
    int64_t k = toks_chat_render(c, req, rn, &o, NULL, 0, err);
    if (k < 0) { *rc = k; return NULL; }
    char *b = malloc((size_t)k + 1);
    int64_t k2 = toks_chat_render(c, req, rn, &o, (uint8_t *)b, (uint64_t)k + 1, err);
    if (k2 != k) { free(b); *rc = k2 < 0 ? k2 : -9999; return NULL; }
    b[k] = 0;
    *rc = 0;
    *n = (size_t)k;
    return b;
}

/* compile + render a template over a request: the text, or NULL with *rc */
static char *run(const char *tmpl, const char *req, int64_t *rc, toks_chat_err *err)
{
    toks_chat *c;
    *rc = toks_chat_compile(&c, tmpl, strlen(tmpl), err);
    if (*rc) return NULL;
    size_t n;
    char *s = render(c, req, strlen(req), 0, rc, &n, err);
    toks_chat_free(c);
    return s;
}

static void expect_text(const char *tmpl, const char *req, const char *want)
{
    toks_chat_err err;
    int64_t rc;
    char *s = run(tmpl, req, &rc, &err);
    CHECK(s && strcmp(s, want) == 0, "%s over %s: got %s (rc %lld %s), want %s", tmpl, req, s ? s : "-",
          (long long)rc, err.msg, want);
    free(s);
}
static void expect_code(const char *tmpl, const char *req, int64_t want)
{
    toks_chat_err err;
    int64_t rc;
    char *s = run(tmpl, req, &rc, &err);
    CHECK(!s && rc == want && err.code == want, "%s over %s: rc %lld err.code %lld (%s), want %lld", tmpl, req,
          (long long)rc, (long long)err.code, err.msg, (long long)want);
    free(s);
}

/* ---- regressions ---- */
static void checkpoint(void)
{
    toks_chat *c = NULL;
    toks_chat_err err;
    const char *dir = "tests/data/chat/no-default";
    CHECK(toks_chat_load(&c, dir, NULL, &err) == TOKS_E_UNSUPPORTED && !c && strstr(err.msg, "default"),
          "missing default: %s", err.msg);
    CHECK(toks_chat_load(&c, "tests/data/chat/ambiguous", NULL, NULL) == TOKS_E_UNSUPPORTED && !c,
          "duplicate default");
    CHECK(!toks_chat_load(&c, dir, "{{ bos_token }}", &err), "override: %s", err.msg);
    uint8_t out[16];
    CHECK(toks_chat_render(c, "{}", 2, NULL, out, sizeof out, NULL) == 1 && out[0] == 'B', "inherited bos");
    toks_chat_images im = {0};
    toks_chat_opts opts = {0, 0, &im};
    CHECK(toks_chat_render(c, "{}", 2, &opts, NULL, 0, &err) == TOKS_E_UNSUPPORTED && err.msg[0],
          "no image metadata");
    toks_chat_free(c);
    const char *tmpl = "{{ bos_token }}{{ additional_special_tokens[1] }}{{ eos_token }}";
    CHECK(!toks_chat_load(&c, "tests/data/chat/checkpoint", tmpl, &err), "specials: %s", err.msg);
    for (int i = 0; i < 2; i++) {
        const char *req = i ? "{}" : "{\"bos_token\":\"!\"}";
        const char *want = i ? "<s>bar</s>" : "!bar</s>";
        int64_t n = toks_chat_render(c, req, strlen(req), NULL, out, sizeof out, &err);
        CHECK(n == (int64_t)strlen(want) && !memcmp(out, want, strlen(want)), "isolated defaults: %s", err.msg);
    }
    toks_chat_free(c);
}

static void regressions(void)
{
    /* DeepSeek V4.1 builds its tool schema a key at a time. A mapping can override the positional dict,
     * but not another keyword argument. */
    expect_text("{{ dict({'x': 1}, **{k: 2}) }}", "{\"k\":\"x\"}", "{'x': 2}");
    expect_text("{{ dict(a=1, **{'b': 2, 'c': 3}) }}", "{}", "{'a': 1, 'b': 2, 'c': 3}");
    expect_code("{{ dict(a=1, **{'a': 2}) }}", "{}", TOKS_CHAT_E_TEMPLATE);
    expect_code("{{ dict(**{1: 2}) }}", "{}", TOKS_CHAT_E_TEMPLATE);
    expect_code("{{ dict(**[]) }}", "{}", TOKS_CHAT_E_TEMPLATE);
    /* %f past the 1100-byte format buffer: python prints all 1202 characters */
    expect_text("{{ ('%.900f' % x)|length }} {{ ('%.900f' % x)[:5] }}", "{\"x\": 1e300}", "1202 10000");
    /* a slice step near INT64_MAX once stepped the index past int64 and read far out of bounds */
    const char *three = "{\"messages\": [{\"content\": \"a\"}, {\"content\": \"b\"}, {\"content\": \"c\"}], "
                        "\"s\": 9223372036854775807, \"t\": -9223372036854775807}";
    expect_text("{{ messages[1::s]|length }} {{ (messages|map(attribute='content')|join)[1::s] }}", three, "1 b");
    expect_text("{{ messages[::t]|length }} {{ (messages|map(attribute='content')|join)[::t] }}", three, "1 c");
    expect_text("{{ range(0, 10, 3)[1::2]|list }} {{ range(5)[::-2]|list }}", "{}", "[3, 9] [4, 2, 0]");
    /* repetition whose size check once wrapped to 0: a 1-byte buffer and 2^62 copies */
    expect_code("{{ ('abcd' * n)|length }}", "{\"n\": 4611686018427387904}", TOKS_CHAT_E_TEMPLATE);
    expect_code("{{ ([1, 2] * n)|length }}", "{\"n\": 4611686018427387904}", TOKS_CHAT_E_TEMPLATE);
    expect_text("{{ 'ab' * 3 }}{{ [1] * 2 }}{{ [] * 5 }}{{ 'x' * -1 }}", "{}", "ababab[1, 1][]");
    /* strftime_now output over the old 512-byte buffer once came back as "" (30 x "FridayJanuary1970Friday") */
    {
        char t[400] = "{{ strftime_now('";
        for (int i = 0; i < 30; i++) strcat(t, "%A%B%Y%A");
        strcat(t, "')|length }}");
        toks_chat *c;
        toks_chat_err err;
        int64_t rc = toks_chat_compile(&c, t, strlen(t), &err);
        CHECK(rc == 0, "strftime template: %s", err.msg);
        if (rc == 0) {
            size_t n;
            char *s = render(c, "{}", 2, 86400, &rc, &n, &err);
            CHECK(s && strcmp(s, "690") == 0, "strftime_now, 690 bytes: %s (%s)", s ? s : "-", err.msg);
            free(s);
            toks_chat_free(c);
        }
    }
    /* an unsupported feature is TOKS_E_UNSUPPORTED with err NULL too (the lexer once fell back to FORMAT) */
    {
        toks_chat *c = NULL;
        CHECK(toks_chat_compile(&c, "{{ 0x10 }}", 10, NULL) == TOKS_E_UNSUPPORTED, "hex literal, err NULL");
        CHECK(toks_chat_compile(&c, "{{ é }}", strlen("{{ é }}"), NULL) == TOKS_E_UNSUPPORTED, "non-ascii name, err NULL");
        CHECK(toks_chat_compile(&c, "{{ 1 +", 6, NULL) == TOKS_E_FORMAT, "syntax error, err NULL");
        toks_chat_free(c);
    }
    /* json python accepts and toks refuses (nesting past 512) is UNSUPPORTED, not FORMAT; not json is FORMAT */
    {
        size_t depth = 600, n = 0;
        char *req = malloc(depth * 2 + 64);
        n += (size_t)snprintf(req, 64, "{\"messages\": [], \"x\": ");
        for (size_t i = 0; i < depth; i++) req[n++] = '[';
        for (size_t i = 0; i < depth; i++) req[n++] = ']';
        req[n++] = '}';
        req[n] = 0;
        toks_chat *c;
        toks_chat_err err;
        if (toks_chat_compile(&c, "x", 1, &err) == 0) {
            int64_t rc = toks_chat_render(c, req, n, NULL, NULL, 0, &err);
            CHECK(rc == TOKS_E_UNSUPPORTED && err.code == rc, "deep json: rc %lld %s", (long long)rc, err.msg);
            rc = toks_chat_render(c, "{\"a\": ", 6, NULL, NULL, 0, &err);
            CHECK(rc == TOKS_E_FORMAT && err.code == rc, "bad json: rc %lld %s", (long long)rc, err.msg);
            toks_chat_free(c);
        }
        if (toks_chat_native(&c, TOKS_CHAT_DSV32, &err) == 0) {
            int64_t rc = toks_chat_render(c, req, n, NULL, NULL, 0, &err);
            CHECK(rc == TOKS_E_UNSUPPORTED && err.code == rc, "deep json, native: rc %lld %s", (long long)rc, err.msg);
            toks_chat_free(c);
        }
        free(req);
    }
}

/* numbers and dates as python prints them whatever locale the host set: the C-locale render, then the same under
 * a comma-decimal locale (the first one this machine has) */
static void locale_check(void)
{
    const char *t = "{{ x }} {{ x|tojson }} {{ 0.7 }} {{ 1e-7 }} {{ '%.3f|%e|%g' % (x, x, x) }} "
                    "{{ '1.5'|float }} {{ x|round(1) }} {{ strftime_now('%A %a %B %b %d %Y %H:%M:%S %p') }}";
    const char *req = "{\"x\": 0.75}";
    const char *want = "0.75 0.75 0.7 1e-07 0.750|7.500000e-01|0.75 1.5 0.8 Friday Fri January Jan 02 1970 00:00:00 AM";
    toks_chat *c;
    toks_chat_err err;
    if (toks_chat_compile(&c, t, strlen(t), &err) != 0) { CHECK(0, "locale template: %s", err.msg); return; }
    static const char *const names[] = {"de_DE.UTF-8", "de_DE.utf8", "de_DE", "fr_FR.UTF-8", "fr_FR.utf8", "German",
                                        "de-DE", NULL};
    const char *used = NULL;
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            for (int i = 0; names[i] && !used; i++) if (setlocale(LC_ALL, names[i])) used = names[i];
            if (!used) { printf("locale: SKIP the comma-decimal pass (no de_DE / fr_FR locale here)\n"); break; }
        }
        int64_t rc;
        size_t n;
        char *s = render(c, req, strlen(req), 86400, &rc, &n, &err);
        CHECK(s && strcmp(s, want) == 0, "locale %s: got %s (%s)", pass ? used : "C", s ? s : "-", err.msg);
        free(s);
    }
    if (used) printf("locale: %s renders as C\n", used);
    setlocale(LC_ALL, "C");
    toks_chat_free(c);
}

/* ---- tests/data/chat/suite.txt ---- */
static uint8_t *slurp(const char *p, size_t *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long m = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)m + 1);
    *n = fread(b, 1, (size_t)m, f);
    fclose(f);
    b[*n] = 0;
    return b;
}

typedef struct { const char *name; uint32_t id; const char *file; const char *kimi; toks_ctx *ctx; void *scr; int tried; } natfmt;
static natfmt nats[] = {
    {"dsv32", TOKS_CHAT_DSV32, "dsv32", NULL, NULL, NULL, 0},
    {"dsv4", TOKS_CHAT_DSV4, "dsv4", NULL, NULL, NULL, 0},
    {"dsv4_0731", TOKS_CHAT_DSV4_0731, "dsv4", NULL, NULL, NULL, 0},
    {"dsv41", TOKS_CHAT_DSV41, "dsv41flash", NULL, NULL, NULL, 0},
    {"k3", TOKS_CHAT_KIMI_K3, "tiktoken.model", "kimik3", NULL, NULL, 0},
    {"k31", TOKS_CHAT_KIMI_K3, "tiktoken.model", "kimik31", NULL, NULL, 0},
};

static toks_ctx *nat_ctx(natfmt *f, void **scr)
{
    if (!f->tried) {
        f->tried = 1;
        const char *dir = getenv(!f->kimi ? "TOKS_TOKENIZER_CACHE" :
                                 !strcmp(f->name, "k31") ? "TOKS_KIMI31_DIR" : "TOKS_KIMI_DIR");
        const char *home = getenv("HOME") ? getenv("HOME") : getenv("USERPROFILE");
        char path[1024];
        if (dir && *dir) snprintf(path, sizeof path, "%s/%s", dir, f->file);
        else snprintf(path, sizeof path, "%s/.cache/toks/%s/%s", home ? home : ".", f->kimi ? f->kimi : "tokenizers", f->file);
        if (toks_load(&f->ctx, path, NULL) != 0) {
            f->ctx = NULL;
            printf("native %s: SKIP the ids (%s not present)\n", f->name, path);
        } else {
            uint64_t sb = toks_scratch_bytes(f->ctx, 1u << 22, 0);
            f->scr = malloc((size_t)sb);
            if (toks_scratch_init(f->ctx, f->scr, sb, 0) < 0) { toks_unload(f->ctx); f->ctx = NULL; }
        }
    }
    *scr = f->scr;
    return f->ctx;
}

static void suite(const char *path)
{
    size_t n;
    uint8_t *b = slurp(path, &n);
    if (!b) { CHECK(0, "cannot read %s (run from the source root)", path); return; }
    const char *vars[16] = {0};
    size_t vlen[16] = {0};
    long nj = 0, nn = 0, nid = 0;
    size_t i = 0;
    while (i < n) {
        char *line = (char *)b + i, *nl = memchr(line, '\n', n - i);
        if (!nl) break;
        *nl = 0;
        i = (size_t)(nl - (char *)b) + 1;
        if (line[0] == '#' || line[0] == 0) continue;
        if (line[0] == 'V') {
            unsigned ix; size_t len;
            if (sscanf(line, "V %u %zu", &ix, &len) != 2 || ix >= 16 || i + len > n) { CHECK(0, "bad V record"); break; }
            vars[ix] = (const char *)b + i; vlen[ix] = len;
            i += len + 1;
        } else if (line[0] == 'J') {
            char name[128], kind[8], h[65];
            unsigned vix; long long now; size_t len;
            if (sscanf(line, "J %127s %7s %64s %u %lld %zu", name, kind, h, &vix, &now, &len) != 6 || vix >= 16 ||
                !vars[vix] || i + len > n) { CHECK(0, "bad J record %s", line); break; }
            const char *tm = (const char *)b + i;
            i += len + 1;
            nj++;
            toks_chat *c;
            toks_chat_err err;
            int64_t rc = toks_chat_compile(&c, tm, len, &err);
            char *s = NULL;
            size_t sn = 0;
            if (rc == 0) { s = render(c, vars[vix], vlen[vix], now, &rc, &sn, &err); toks_chat_free(c); }
            if (!strcmp(kind, "ok")) {
                char got[65] = "-";
                if (s) sha_hex(s, sn, got);
                CHECK(s && !strcmp(got, h), "jinja %s: %s", name, s ? "render differs" : err.msg);
            } else if (!strcmp(kind, "unsup")) {
                CHECK(!s && rc == TOKS_E_UNSUPPORTED, "jinja %s: want UNSUPPORTED, got rc %lld", name, (long long)rc);
            } else {
                CHECK(!s, "jinja %s: jinja2 raised, toks rendered", name);
            }
            free(s);
        } else if (line[0] == 'N') {
            char fmt[16], kind[8], th[65], ih[65];
            size_t nids, len;
            if (sscanf(line, "N %15s %7s %64s %64s %zu %zu", fmt, kind, th, ih, &nids, &len) != 6 || i + len > n) {
                CHECK(0, "bad N record %s", line); break;
            }
            const char *req = (const char *)b + i;
            i += len + 1;
            natfmt *f = NULL;
            for (size_t k = 0; k < sizeof nats / sizeof *nats; k++) if (!strcmp(nats[k].name, fmt)) f = &nats[k];
            if (!f) { CHECK(0, "unknown native format %s", fmt); continue; }
            nn++;
            toks_chat *c;
            toks_chat_err err;
            if (toks_chat_native(&c, f->id, &err) != 0) { CHECK(0, "toks_chat_native %s", fmt); continue; }
            int64_t rc;
            size_t sn = 0;
            char *s = render(c, req, len, 0, &rc, &sn, &err);
            if (!strcmp(kind, "ok")) {
                char got[65] = "-";
                if (s) sha_hex(s, sn, got);
                CHECK(s && !strcmp(got, th), "native %s #%ld: %s", fmt, nn, s ? "render differs" : err.msg);
                void *scr;
                toks_ctx *ctx = s ? nat_ctx(f, &scr) : NULL;
                if (ctx) {
                    uint32_t *ids = malloc(nids * 4 + 4);
                    int64_t k = toks_chat_encode(c, ctx, req, len, NULL, 0, ids, nids, scr, &err);
                    char gi[65] = "-";
                    if (k == (int64_t)nids) sha_hex(ids, nids * 4, gi);
                    CHECK(k == (int64_t)nids && !strcmp(gi, ih), "native %s #%ld ids: %lld ids (want %zu)%s", fmt, nn,
                          (long long)k, nids, k == (int64_t)nids ? ", different" : "");
                    free(ids);
                    nid++;
                }
            } else {
                CHECK(!s, "native %s #%ld: the encoder raised, toks rendered", fmt, nn);
            }
            free(s);
            toks_chat_free(c);
        } else {
            CHECK(0, "unknown record %.20s", line);
            break;
        }
    }
    printf("suite: %ld jinja cases, %ld native cases (%ld with ids)\n", nj, nn, nid);
    free(b);
}

/* toks_encode failing (no scratch) reaches err too, not only the return value */
static void encode_error(void)
{
    void *scr;
    toks_ctx *ctx = nat_ctx(&nats[0], &scr);
    if (!ctx) return;
    toks_chat *c;
    toks_chat_err err;
    if (toks_chat_native(&c, TOKS_CHAT_DSV32, &err) != 0) return;
    const char *req = "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}";
    int64_t rc = toks_chat_encode(c, ctx, req, strlen(req), NULL, 0, NULL, 0, NULL, &err);
    CHECK(rc < 0 && err.code == rc && err.msg[0], "encode without scratch: rc %lld err.code %lld '%s'", (long long)rc,
          (long long)err.code, err.msg);
    toks_chat_free(c);
}

void test_markers(void);

int main(int argc, char **argv)
{
    test_markers();
    checkpoint();
    regressions();
    locale_check();
    suite(argc > 1 ? argv[1] : "tests/data/chat/suite.txt");
    encode_error();
    for (size_t k = 0; k < sizeof nats / sizeof *nats; k++) { toks_unload(nats[k].ctx); free(nats[k].scr); }
    printf("test_chat: %ld checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
