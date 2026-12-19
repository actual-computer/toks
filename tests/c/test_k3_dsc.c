/*
 * test_k3_dsc.c: K3 of the dsc template (DeepSeek-Coder / DeepSeek-LLM P19 and P29):
 * verifies NEON / AVX2 kernels bit-identical to the C twin across edge cases,
 * overlapping Unicode classes, block boundaries, CJK/Hangul shortcuts, invalid UTF-8,
 * cap pagination, ABI register preservation, and guard pages.
 */
#include "classes.h"
#include "compile.h"
#include "cpu.h"
#include "kernels.h"
#include "guard.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *name; uint32_t params; uint32_t cls_flags; } variant;
static const variant VARIANTS[2] = {
    { "dsc_p29", 0u,              TOKS_CLASSES_DSC_P29 },
    { "dsc_p19", TOKS_TP_DSC_P19, TOKS_CLASSES_DSC_P19 },
};

static uint8_t cls_buf[2][128 + 2 * 0x1100 + 0x1100 * 256];
static toks_class_tables CTAB[2];
static toks_tables TT[2];

static int failures;
static uint64_t checks;

#define MAXCASE 4096

static uint64_t scan_all(toks_k3_fn fn, const toks_tables *t, const uint8_t *text, uint64_t len, uint64_t cap,
                         uint32_t *out)
{
    uint64_t pos = 0u, n = 0u;
    while (pos < len) {
        toks_k3_args a = { text, len, pos, out + n, cap, 0u, 0u, 0u };
        uint64_t m = fn(t, &a);
        if (m == 0u || m > cap || a.n != m || a.pos != out[n + m - 1u] || a.pos <= pos || a.pos > len) {
            fprintf(stderr, "FAIL bad return m=%" PRIu64 " pos=%" PRIu64 "->%" PRIu64 " len=%" PRIu64 "\n",
                    m, pos, a.pos, len);
            failures++;
            return n;
        }
        n += m;
        pos = a.pos;
    }
    return n;
}

static uint32_t host_tier(void)
{
    uint64_t f = toks_cpu_features();
#if TOKS_HAVE_K3_DSC_NEON
    if (TOKS_CPU_HAS(f, TOKS_FEAT_NEON_TIER)) { return TOKS_TIER_NEON; }
#elif TOKS_HAVE_K3_DSC_AVX2
    if (TOKS_CPU_HAS(f, TOKS_FEAT_AVX2_TIER)) { return TOKS_TIER_AVX2; }
#endif
    (void)f;
    return TOKS_TIER_SCALAR;
}

static uint64_t call_tier(const toks_tables *t, toks_k3_args *a)
{
    return toks_k3_dsc(t, a, host_tier());
}

static void check_abi(const toks_tables *t, toks_k3_args *a)
{
    uint64_t rep = 0u;
    uint32_t tier = host_tier();
#if TOKS_HAVE_K3_DSC_NEON
    if (tier == TOKS_TIER_NEON) {
        (void)toks_abicheck_call((const void *)(uintptr_t)toks_k3_scan_dsc_neon, (uint64_t)(uintptr_t)t,
                                 (uint64_t)(uintptr_t)a, &rep);
    }
#elif TOKS_HAVE_K3_DSC_AVX2
    if (tier == TOKS_TIER_AVX2 || tier == TOKS_TIER_AVX512) {
        (void)toks_abicheck_call((const void *)(uintptr_t)toks_k3_scan_dsc_avx2, (uint64_t)(uintptr_t)t,
                                 (uint64_t)(uintptr_t)a, &rep);
    }
#else
    (void)tier; (void)t; (void)a;
#endif
    checks++;
    if (rep != 0u) {
        failures++;
        if (failures < 20) { fprintf(stderr, "FAIL abi clobber mask %#" PRIx64 "\n", rep); }
    }
}

static void check_case(int vi, const char *label, const uint8_t *text, uint64_t len)
{
    static uint32_t want[MAXCASE], got[MAXCASE];
    const toks_tables *t = &TT[vi];
    uint64_t wn = scan_all(toks_k3_scan_dsc_c, t, text, len, MAXCASE, want);
    uint64_t gn = scan_all(call_tier, t, text, len, MAXCASE, got);
    checks++;
    if (gn != wn || (wn != 0u && memcmp(want, got, (size_t)wn * 4u) != 0)) {
        failures++;
        if (failures < 20) {
            fprintf(stderr, "FAIL %s %s: n want %" PRIu64 " got %" PRIu64 " (len %" PRIu64 ")\n",
                    VARIANTS[vi].name, label, wn, gn, len);
        }
    }
    /* cap=1 and cap=7 pagination */
    static const uint64_t CAPS[2] = { 1u, 7u };
    for (int ci = 0; ci < 2; ci++) {
        uint64_t pn = scan_all(call_tier, t, text, len, CAPS[ci], got);
        checks++;
        if (pn != wn || (wn != 0u && memcmp(want, got, (size_t)wn * 4u) != 0)) {
            failures++;
            if (failures < 20) {
                fprintf(stderr, "FAIL %s %s cap=%" PRIu64 ": n want %" PRIu64 " got %" PRIu64 "\n",
                        VARIANTS[vi].name, label, CAPS[ci], wn, pn);
            }
        }
    }
    /* direct ABI register check on >= 4-byte inputs */
    if (len >= 4u) {
        toks_k3_args a = { text, len, 0u, got, MAXCASE, 0u, 0u, 0u };
        check_abi(t, &a);
    }
}

static void case_both(const char *label, const uint8_t *text, uint64_t len)
{
    check_case(0, label, text, len);
    check_case(1, label, text, len);
}

static void s(const char *label, const char *str) { case_both(label, (const uint8_t *)str, strlen(str)); }

int main(void)
{
    for (int i = 0; i < 2; i++) {
        int used = toks_classes_build(VARIANTS[i].cls_flags, cls_buf[i], sizeof cls_buf[i], &CTAB[i]);
        if (used <= 0) { fprintf(stderr, "classes build failed\n"); return 2; }
        memset(&TT[i], 0, sizeof TT[i]);
        TT[i].magic = TOKS_TABLES_MAGIC;
        TT[i].version = TOKS_TABLES_VERSION;
        TT[i].tmpl = TOKS_TMPL_DSC;
        TT[i].tmpl_params = VARIANTS[i].params;
        TT[i].cls_ascii = CTAB[i].ascii;
        TT[i].cls_stage1 = CTAB[i].stage1;
        TT[i].cls_stage2 = CTAB[i].stage2;
        TT[i].cls_nblocks = CTAB[i].n_blocks;
        int64_t cf = toks_compile_cls_flags(&TT[i]);
        if (cf != TOKS_TF_CJK_D) {
            fprintf(stderr, "FAIL %s cls_flags %" PRId64 " != TOKS_TF_CJK_D\n", VARIANTS[i].name, cf);
            return 1;
        }
        TT[i].flags = (uint32_t)cf;
    }

    s("empty", "");
    s("ascii prose", "Hello, world! This is a test: a+b = 12345; foo_bar(x, y) -> $99.\r\n\tNext line   ");
    s("digits", "0123456789 12 345 6789 \xC2\xB2\xD9\xA3\xEF\xBC\x90");
    s("ws trails", "   a   !   $   \x00   \n\r\n   ");
    s("cjk hangul", "\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95 \xED\x95\x9C\xEA\xB8\x80 a\xE4\xB8\xAD b  \xE4\xB8\xAD!\xE3\x80\x80\xE3\x80\x82");
    s("overlaps", "a\xC3\xA9" "b \xC3\xA9" "a \xEF\xBC\xA1\xEF\xBC\x81 \xE2\x80\x98\xE2\x80\x99\xE3\x80\x80\xE2\x80\x80\xC2\xA0" "x");
    s("long cjk 96B",
      "\xE4\xB8\xAD\xE6\x96\x87\xE4\xB8\xAD\xE6\x96\x87\xE4\xB8\xAD\xE6\x96\x87\xE4\xB8\xAD\xE6\x96\x87"
      "\xE4\xB8\xAD\xE6\x96\x87\xE4\xB8\xAD\xE6\x96\x87\xE4\xB8\xAD\xE6\x96\x87\xE4\xB8\xAD\xE6\x96\x87"
      "\xEA\xB0\x80\xEB\x82\x98\xEB\x8B\xA4\xEB\x9D\xBC\xEA\xB0\x80\xEB\x82\x98\xEB\x8B\xA4\xEB\x9D\xBC"
      " hello 12345 != $x \xE4\xB8\xAD\xE6\x96\x87");
    s("long spaces", "a                                                                    b");
    {
        static const uint8_t salad[] = {
            'a', 0x00, ' ', ' ', 'b', 0xC3, 0xA9, 0xE0, 0x80, 0x80, 'c', 0xED, 0xA0, 0x80,
            0xF0, 0x9F, 0x98, 0x80, 0x80, 0xFF, '$', '+', '<', '=', '>', '!', '?', '1', '2'
        };
        case_both("salad", salad, sizeof salad);
    }

    /* guard pages + deterministic random lengths 0..255 across ASCII, CJK, Hangul, overlaps, invalid bytes */
    {
        uint64_t seed = 0x44534331ull;
        static const uint8_t pool[] =
            "abAZ09!$+=<>? \t\r\n\x00\x7F\xC2\xA0\xC2\xB2\xC3\xA9\xE2\x80\x80\xE2\x80\x98\xE3\x80\x80\xE3\x80\x82"
            "\xE4\xB8\xAD\xE6\x96\x87\xEA\xB0\x80\xED\x95\x9C\xEF\xBC\x81\xEF\xBC\xA1\xF0\x9F\x98\x80\x80\xFF";
        uint8_t buf[256];
        for (uint64_t len = 0u; len <= 255u; len++) {
            for (uint64_t i = 0u; i < len; i++) {
                buf[i] = pool[guard_rng(&seed) % (sizeof pool - 1u)];
            }
            for (int where = 0; where < 2; where++) {
                guard_buf g = { 0 };
                uint8_t *p = guard_alloc(&g, (size_t)len, where, 0);
                if (!p) { fprintf(stderr, "guard_alloc failed\n"); return 2; }
                memcpy(p, buf, (size_t)len);
                case_both("guard", p, len);
                guard_free(&g);
            }
        }
    }

    printf("test_k3_dsc: %" PRIu64 " checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
