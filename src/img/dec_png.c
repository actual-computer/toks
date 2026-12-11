/* SPDX-License-Identifier: Apache-2.0 */
/*
 * dec_png.c: built-in zero-dependency pure C17 Pillow-exact PNG decoder.
 *
 * Matches Pillow PngImagePlugin + ZipDecode semantics:
 *  - All 15 PNG (colour_type, bit_depth) pairs mapped to exact PIL modes (1, L, P, LA, RGB, RGBA, I;16).
 *  - CRC-32 verified on chunks before the first IDAT; IDAT and trailing CRCs unread as in Pillow.
 *  - Repeated IHDR before IDAT must repeat the first 13 bytes; APNG pre-IDAT fcTL must match full canvas.
 *  - PLTE (last before IDAT, <= 256 whole entries, remainder (0,0,0,255)) and tRNS (simple regex form
 *    and byte-array form for P, big-endian u16 for gray, mode 1 nonzero->255, RGB length >= 6).
 *  - Consecutive IDAT/DDAT chunks fed in <= 64 KiB slices (never spanning two chunks), one inflate
 *    step per row; clean stream end on row boundary leaves trailing rows zeroed; mid-row end refused.
 *  - Post-IDAT load_end chunk walk for late tRNS (stopping on IEND / IHDR / fcTL / non-word tag / EOF).
 *  - A fast source for well-formed non-interlaced streams (whole-stream pinf.c inflate, 8-row wavefront unfilter)
 *    that hands anything it does not fully vouch for back to the exact per-row path above, so results are the same.
 *  - All 5 PNG row filters (NEON / AVX2 vectorized Up & Avg with bit-exact scalar fallback) + Adam7.
 *  - Zero writable globals; every read bounded by len; 64-bit overflow checks; decompression bomb limit.
 */
#include "img.h"
#include "inflate.h"
#include "pinf.h"

#include <stdlib.h>
#include <string.h>

#if defined(TIMG_ARCH_ARM64)
#  include <arm_neon.h>
#elif defined(TIMG_ARCH_X86_64)
#  include <immintrin.h>
#endif

#if defined(TIMG_ARCH_X86_64) && (defined(__GNUC__) || defined(__clang__))
#  define TIMG_TARGET_AVX2 __attribute__((target("avx2")))
#else
#  define TIMG_TARGET_AVX2
#endif

#define PNG_TAG(a, b, c, d) \
    (((uint32_t)(uint8_t)(a) << 24) | ((uint32_t)(uint8_t)(b) << 16) | \
     ((uint32_t)(uint8_t)(c) << 8)  |  (uint32_t)(uint8_t)(d))

/* ---- IEEE 802.3 CRC-32 table (static const) ---------------------------------------------------------- */

static const uint32_t k_crc32_tab[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du
};

static uint32_t png_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc = k_crc32_tab[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

/* ---- PNG format descriptors (static const) ----------------------------------------------------------- */

typedef struct png_kind {
    uint8_t ctype;
    uint8_t depth;
    uint8_t mode;
    uint8_t obpp;
    uint8_t sub;
    uint8_t mul;
    uint8_t ibpp;
    uint8_t ident;
    uint8_t sel[4];
} png_kind;

static const png_kind k_png_kinds[15] = {
    { 0u,  1u, TOKS_IMG_MODE_1,    1u, 1u, 255u, 0u, 0u, { 0u, 0u, 0u, 0u } },
    { 0u,  2u, TOKS_IMG_MODE_L,    1u, 1u,  85u, 0u, 0u, { 0u, 0u, 0u, 0u } },
    { 0u,  4u, TOKS_IMG_MODE_L,    1u, 1u,  17u, 0u, 0u, { 0u, 0u, 0u, 0u } },
    { 0u,  8u, TOKS_IMG_MODE_L,    1u, 0u,   0u, 1u, 1u, { 0u, 0u, 0u, 0u } },
    { 0u, 16u, TOKS_IMG_MODE_I16,  2u, 0u,   0u, 2u, 0u, { 1u, 0u, 0u, 0u } },
    { 2u,  8u, TOKS_IMG_MODE_RGB,  3u, 0u,   0u, 3u, 1u, { 0u, 1u, 2u, 0u } },
    { 2u, 16u, TOKS_IMG_MODE_RGB,  3u, 0u,   0u, 6u, 0u, { 0u, 2u, 4u, 0u } },
    { 3u,  1u, TOKS_IMG_MODE_P,    1u, 1u,   1u, 0u, 0u, { 0u, 0u, 0u, 0u } },
    { 3u,  2u, TOKS_IMG_MODE_P,    1u, 1u,   1u, 0u, 0u, { 0u, 0u, 0u, 0u } },
    { 3u,  4u, TOKS_IMG_MODE_P,    1u, 1u,   1u, 0u, 0u, { 0u, 0u, 0u, 0u } },
    { 3u,  8u, TOKS_IMG_MODE_P,    1u, 0u,   0u, 1u, 1u, { 0u, 0u, 0u, 0u } },
    { 4u,  8u, TOKS_IMG_MODE_LA,   2u, 0u,   0u, 2u, 1u, { 0u, 1u, 0u, 0u } },
    { 4u, 16u, TOKS_IMG_MODE_RGBA, 4u, 0u,   0u, 4u, 0u, { 0u, 0u, 0u, 2u } },
    { 6u,  8u, TOKS_IMG_MODE_RGBA, 4u, 0u,   0u, 4u, 1u, { 0u, 1u, 2u, 3u } },
    { 6u, 16u, TOKS_IMG_MODE_RGBA, 4u, 0u,   0u, 8u, 0u, { 0u, 2u, 4u, 6u } }
};

static const uint8_t k_png_chan[7] = { 1u, 0u, 3u, 1u, 2u, 0u, 4u };
static const uint8_t k_png_sig[8] = { 0x89u, 'P', 'N', 'G', 13u, 10u, 26u, 10u };

static const uint8_t k_pass_one[1][4] = {
    { 0u, 0u, 1u, 1u }
};

static const uint8_t k_pass_adam7[7][4] = {
    { 0u, 0u, 8u, 8u },
    { 4u, 0u, 8u, 8u },
    { 0u, 4u, 4u, 8u },
    { 2u, 0u, 4u, 4u },
    { 0u, 2u, 2u, 4u },
    { 1u, 0u, 2u, 2u },
    { 0u, 1u, 1u, 2u }
};

/* ---- Row unfilters (scalar + NEON + AVX2 for Sub, Up, Avg, Paeth) ------------------------------------ */

static void png_unfilter_sub_scalar(uint8_t *row, size_t n, uint32_t bpp)
{
    for (size_t i = (size_t)bpp; i < n; i++) {
        row[i] = (uint8_t)(row[i] + row[i - bpp]);
    }
}

static void png_unfilter_up_scalar(uint8_t *row, const uint8_t *prior, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        row[i] = (uint8_t)(row[i] + prior[i]);
    }
}

static void png_unfilter_avg_scalar(uint8_t *row, const uint8_t *prior, size_t n, uint32_t bpp)
{
    size_t i = 0u;
    size_t first = ((size_t)bpp < n) ? (size_t)bpp : n;
    for (; i < first; i++) {
        row[i] = (uint8_t)(row[i] + (prior[i] >> 1));
    }
    for (; i < n; i++) {
        uint32_t avg = ((uint32_t)row[i - bpp] + (uint32_t)prior[i]) >> 1;
        row[i] = (uint8_t)(row[i] + (uint8_t)avg);
    }
}

static inline uint8_t paeth_pred_scalar(int32_t a, int32_t b, int32_t c)
{
    int32_t da = b - c;
    int32_t db = a - c;
    int32_t dc = da + db;
    int32_t pa = (da < 0) ? -da : da;
    int32_t pb = (db < 0) ? -db : db;
    int32_t pc = (dc < 0) ? -dc : dc;
    int32_t bc = (pb <= pc) ? b : c;
    int32_t min_bc = (pb <= pc) ? pb : pc;
    return (uint8_t)((pa <= min_bc) ? a : bc);
}

static void png_unfilter_paeth_scalar(uint8_t *row, const uint8_t *prior, size_t n, uint32_t bpp)
{
    size_t first = ((size_t)bpp < n) ? (size_t)bpp : n;
    for (size_t i = 0u; i < first; i++) {
        row[i] = (uint8_t)(row[i] + prior[i]);
    }
    for (size_t i = first; i < n; i++) {
        uint8_t pr = paeth_pred_scalar((int32_t)row[i - bpp],
                                       (int32_t)prior[i],
                                       (int32_t)prior[i - bpp]);
        row[i] = (uint8_t)(row[i] + pr);
    }
}

#if defined(TIMG_ARCH_ARM64)
static void png_unfilter_sub_neon(uint8_t *row, size_t n, uint32_t bpp)
{
    if (n <= (size_t)bpp || (bpp != 3u && bpp != 4u && bpp != 6u && bpp != 8u)) {
        png_unfilter_sub_scalar(row, n, bpp);
        return;
    }
    size_t i = (size_t)bpp;
    if (bpp == 4u) {
        uint32_t prev4 = 0u;
        memcpy(&prev4, row, 4u);
        uint8x8_t a = vreinterpret_u8_u32(vdup_n_u32(prev4));
        for (; i + 4u <= n; i += 4u) {
            uint32_t x4 = 0u;
            memcpy(&x4, row + i, 4u);
            a = vadd_u8(a, vreinterpret_u8_u32(vdup_n_u32(x4)));
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(a), 0);
            memcpy(row + i, &out4, 4u);
        }
    } else if (bpp == 8u) {
        uint8x8_t a = vld1_u8(row);
        for (; i + 8u <= n; i += 8u) {
            a = vadd_u8(a, vld1_u8(row + i));
            vst1_u8(row + i, a);
        }
    } else if (bpp == 3u) {
        uint32_t prev4 = 0u;
        memcpy(&prev4, row, 3u);
        uint8x8_t a = vreinterpret_u8_u32(vdup_n_u32(prev4));
        for (; i + 4u <= n; i += 3u) {
            uint32_t x4 = 0u;
            memcpy(&x4, row + i, 4u);
            a = vadd_u8(a, vreinterpret_u8_u32(vdup_n_u32(x4)));
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(a), 0);
            memcpy(row + i, &out4, 3u);
        }
    } else { /* bpp == 6u */
        uint64_t prev8 = 0ull;
        memcpy(&prev8, row, 6u);
        uint8x8_t a = vreinterpret_u8_u64(vdup_n_u64(prev8));
        for (; i + 8u <= n; i += 6u) {
            a = vadd_u8(a, vld1_u8(row + i));
            uint64_t out8 = vget_lane_u64(vreinterpret_u64_u8(a), 0);
            memcpy(row + i, &out8, 6u);
        }
    }
    for (; i < n; i++) {
        row[i] = (uint8_t)(row[i] + row[i - bpp]);
    }
}

static void png_unfilter_up_neon(uint8_t *row, const uint8_t *prior, size_t n)
{
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        uint8x16_t a0 = vld1q_u8(row + i);
        uint8x16_t b0 = vld1q_u8(prior + i);
        uint8x16_t a1 = vld1q_u8(row + i + 16u);
        uint8x16_t b1 = vld1q_u8(prior + i + 16u);
        uint8x16_t a2 = vld1q_u8(row + i + 32u);
        uint8x16_t b2 = vld1q_u8(prior + i + 32u);
        uint8x16_t a3 = vld1q_u8(row + i + 48u);
        uint8x16_t b3 = vld1q_u8(prior + i + 48u);
        vst1q_u8(row + i,       vaddq_u8(a0, b0));
        vst1q_u8(row + i + 16u, vaddq_u8(a1, b1));
        vst1q_u8(row + i + 32u, vaddq_u8(a2, b2));
        vst1q_u8(row + i + 48u, vaddq_u8(a3, b3));
    }
    for (; i + 16u <= n; i += 16u) {
        vst1q_u8(row + i, vaddq_u8(vld1q_u8(row + i), vld1q_u8(prior + i)));
    }
    for (; i < n; i++) {
        row[i] = (uint8_t)(row[i] + prior[i]);
    }
}

static void png_unfilter_avg_neon(uint8_t *row, const uint8_t *prior, size_t n, uint32_t bpp)
{
    if (n <= (size_t)bpp || (bpp != 3u && bpp != 4u && bpp != 6u && bpp != 8u)) {
        png_unfilter_avg_scalar(row, prior, n, bpp);
        return;
    }

    for (size_t i = 0u; i < (size_t)bpp; i++) {
        row[i] = (uint8_t)(row[i] + (prior[i] >> 1));
    }

    size_t i = (size_t)bpp;
    if (bpp == 4u) {
        uint32_t prev4 = 0u;
        memcpy(&prev4, row, 4u);
        uint8x8_t a = vreinterpret_u8_u32(vdup_n_u32(prev4));
        for (; i + 4u <= n; i += 4u) {
            uint32_t b4 = 0u, x4 = 0u;
            memcpy(&b4, prior + i, 4u);
            memcpy(&x4, row + i, 4u);
            uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(b4));
            uint8x8_t x = vreinterpret_u8_u32(vdup_n_u32(x4));
            a = vadd_u8(x, vhadd_u8(a, b));
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(a), 0);
            memcpy(row + i, &out4, 4u);
        }
    } else if (bpp == 8u) {
        uint8x8_t a = vld1_u8(row);
        for (; i + 8u <= n; i += 8u) {
            uint8x8_t b = vld1_u8(prior + i);
            uint8x8_t x = vld1_u8(row + i);
            a = vadd_u8(x, vhadd_u8(a, b));
            vst1_u8(row + i, a);
        }
    } else if (bpp == 3u) {
        uint32_t prev4 = 0u;
        memcpy(&prev4, row, 3u);
        uint8x8_t a = vreinterpret_u8_u32(vdup_n_u32(prev4));
        for (; i + 4u <= n; i += 3u) {
            uint32_t b4 = 0u, x4 = 0u;
            memcpy(&b4, prior + i, 4u);
            memcpy(&x4, row + i, 4u);
            uint8x8_t b = vreinterpret_u8_u32(vdup_n_u32(b4));
            uint8x8_t x = vreinterpret_u8_u32(vdup_n_u32(x4));
            a = vadd_u8(x, vhadd_u8(a, b));
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(a), 0);
            memcpy(row + i, &out4, 3u);
        }
    } else { /* bpp == 6u */
        uint64_t prev8 = 0ull;
        memcpy(&prev8, row, 6u);
        uint8x8_t a = vreinterpret_u8_u64(vdup_n_u64(prev8));
        for (; i + 8u <= n; i += 6u) {
            uint8x8_t b = vld1_u8(prior + i);
            uint8x8_t x = vld1_u8(row + i);
            a = vadd_u8(x, vhadd_u8(a, b));
            uint64_t out8 = vget_lane_u64(vreinterpret_u64_u8(a), 0);
            memcpy(row + i, &out8, 6u);
        }
    }

    for (; i < n; i++) {
        uint32_t avg = ((uint32_t)row[i - bpp] + (uint32_t)prior[i]) >> 1;
        row[i] = (uint8_t)(row[i] + (uint8_t)avg);
    }
}

static inline uint8x8_t paeth_neon_u8(uint8x8_t a, uint8x8_t b, uint8x8_t c)
{
    int16x8_t da = vreinterpretq_s16_u16(vsubl_u8(b, c));
    int16x8_t db = vreinterpretq_s16_u16(vsubl_u8(a, c));
    uint16x8_t pa = vabdl_u8(b, c);
    uint16x8_t pb = vabdl_u8(a, c);
    int16x8_t dc = vaddq_s16(da, db);
    uint16x8_t le_ab = vcleq_u16(pa, pb);
    uint16x8_t pc = vreinterpretq_u16_s16(vabsq_s16(dc));
    uint16x8_t le_ac = vcleq_u16(pa, pc);
    uint16x8_t le_bc = vcleq_u16(pb, pc);
    uint8x8_t m_bc = vmovn_u16(le_bc);
    uint8x8_t m_a  = vmovn_u16(vandq_u16(le_ab, le_ac));
    return vbsl_u8(m_a, a, vbsl_u8(m_bc, b, c));
}

static void png_unfilter_paeth_neon(uint8_t *row, const uint8_t *prior, size_t n, uint32_t bpp)
{
    if (n <= (size_t)bpp || (bpp != 3u && bpp != 4u && bpp != 6u && bpp != 8u)) {
        png_unfilter_paeth_scalar(row, prior, n, bpp);
        return;
    }

    for (size_t i = 0u; i < (size_t)bpp; i++) {
        row[i] = (uint8_t)(row[i] + prior[i]);
    }

    size_t i = (size_t)bpp;
    if (bpp == 4u) {
        uint32_t a4 = 0u, c4 = 0u;
        memcpy(&a4, row, 4u);
        memcpy(&c4, prior, 4u);
        uint8x8_t a = vreinterpret_u8_u32(vdup_n_u32(a4));
        uint8x8_t c = vreinterpret_u8_u32(vdup_n_u32(c4));
        for (; i + 8u <= n; i += 4u) {
            uint8x8_t b = vld1_u8(prior + i);
            uint8x8_t x = vld1_u8(row + i);
            a = vadd_u8(x, paeth_neon_u8(a, b, c));
            c = b;
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(a), 0);
            memcpy(row + i, &out4, 4u);
        }
    } else if (bpp == 3u) {
        uint32_t a4 = 0u, c4 = 0u;
        memcpy(&a4, row, 3u);
        memcpy(&c4, prior, 3u);
        uint8x8_t a = vreinterpret_u8_u32(vdup_n_u32(a4));
        uint8x8_t c = vreinterpret_u8_u32(vdup_n_u32(c4));
        for (; i + 8u <= n; i += 3u) {
            uint8x8_t b = vld1_u8(prior + i);
            uint8x8_t x = vld1_u8(row + i);
            a = vadd_u8(x, paeth_neon_u8(a, b, c));
            c = b;
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(a), 0);
            memcpy(row + i, &out4, 3u);
        }
    } else if (bpp == 8u) {
        uint8x8_t a = vld1_u8(row);
        uint8x8_t c = vld1_u8(prior);
        for (; i + 8u <= n; i += 8u) {
            uint8x8_t b = vld1_u8(prior + i);
            uint8x8_t x = vld1_u8(row + i);
            a = vadd_u8(x, paeth_neon_u8(a, b, c));
            c = b;
            vst1_u8(row + i, a);
        }
    } else { /* bpp == 6u */
        uint64_t a8 = 0ull, c8 = 0ull;
        memcpy(&a8, row, 6u);
        memcpy(&c8, prior, 6u);
        uint8x8_t a = vreinterpret_u8_u64(vdup_n_u64(a8));
        uint8x8_t c = vreinterpret_u8_u64(vdup_n_u64(c8));
        for (; i + 8u <= n; i += 6u) {
            uint8x8_t b = vld1_u8(prior + i);
            uint8x8_t x = vld1_u8(row + i);
            a = vadd_u8(x, paeth_neon_u8(a, b, c));
            c = b;
            uint64_t out8 = vget_lane_u64(vreinterpret_u64_u8(a), 0);
            memcpy(row + i, &out8, 6u);
        }
    }

    for (; i < n; i++) {
        uint8_t pr = paeth_pred_scalar((int32_t)row[i - bpp],
                                       (int32_t)prior[i],
                                       (int32_t)prior[i - bpp]);
        row[i] = (uint8_t)(row[i] + pr);
    }
}
#endif /* TIMG_ARCH_ARM64 */

#if defined(TIMG_ARCH_X86_64)
static TIMG_TARGET_AVX2 void png_unfilter_sub_avx2(uint8_t *row, size_t n, uint32_t bpp)
{
    if (n <= (size_t)bpp || (bpp != 3u && bpp != 4u && bpp != 6u && bpp != 8u)) {
        png_unfilter_sub_scalar(row, n, bpp);
        return;
    }
    size_t i = (size_t)bpp;
    if (bpp == 4u || bpp == 3u) {
        uint32_t prev4 = 0u;
        memcpy(&prev4, row, (size_t)bpp);
        __m128i a = _mm_cvtsi32_si128((int)prev4);
        for (; i + 4u <= n; i += (size_t)bpp) {
            uint32_t x4 = 0u;
            memcpy(&x4, row + i, 4u);
            a = _mm_add_epi8(a, _mm_cvtsi32_si128((int)x4));
            uint32_t out4 = (uint32_t)_mm_cvtsi128_si32(a);
            if (bpp == 4u) {
                memcpy(row + i, &out4, 4u);
            } else {
                memcpy(row + i, &out4, 3u);
            }
        }
    } else { /* bpp == 6u || bpp == 8u */
        uint64_t prev8 = 0ull;
        memcpy(&prev8, row, (size_t)bpp);
        __m128i a = _mm_cvtsi64_si128((long long)prev8);
        for (; i + 8u <= n; i += (size_t)bpp) {
            uint64_t x8 = 0ull;
            memcpy(&x8, row + i, 8u);
            a = _mm_add_epi8(a, _mm_cvtsi64_si128((long long)x8));
            uint64_t out8 = (uint64_t)_mm_cvtsi128_si64(a);
            if (bpp == 8u) {
                memcpy(row + i, &out8, 8u);
            } else {
                memcpy(row + i, &out8, 6u);
            }
        }
    }
    for (; i < n; i++) {
        row[i] = (uint8_t)(row[i] + row[i - bpp]);
    }
}

static TIMG_TARGET_AVX2 void png_unfilter_up_avx2(uint8_t *row, const uint8_t *prior, size_t n)
{
    size_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(row + i));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(const void *)(prior + i));
        __m256i a1 = _mm256_loadu_si256((const __m256i *)(const void *)(row + i + 32u));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(const void *)(prior + i + 32u));
        _mm256_storeu_si256((__m256i *)(void *)(row + i),       _mm256_add_epi8(a0, b0));
        _mm256_storeu_si256((__m256i *)(void *)(row + i + 32u), _mm256_add_epi8(a1, b1));
    }
    for (; i + 32u <= n; i += 32u) {
        __m256i a0 = _mm256_loadu_si256((const __m256i *)(const void *)(row + i));
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(const void *)(prior + i));
        _mm256_storeu_si256((__m256i *)(void *)(row + i), _mm256_add_epi8(a0, b0));
    }
    for (; i < n; i++) {
        row[i] = (uint8_t)(row[i] + prior[i]);
    }
}

static TIMG_TARGET_AVX2 void png_unfilter_avg_avx2(uint8_t *row, const uint8_t *prior, size_t n, uint32_t bpp)
{
    if (n <= (size_t)bpp || (bpp != 3u && bpp != 4u && bpp != 6u && bpp != 8u)) {
        png_unfilter_avg_scalar(row, prior, n, bpp);
        return;
    }

    for (size_t i = 0u; i < (size_t)bpp; i++) {
        row[i] = (uint8_t)(row[i] + (prior[i] >> 1));
    }

    /* floor((a + b) / 2) = avg_epu8(a, b) - ((a ^ b) & 1) */
    const __m128i ones = _mm_set1_epi8(1);
    size_t i = (size_t)bpp;
    if (bpp == 4u) {
        uint32_t prev4 = 0u;
        memcpy(&prev4, row, 4u);
        __m128i a = _mm_cvtsi32_si128((int)prev4);
        for (; i + 4u <= n; i += 4u) {
            uint32_t b4 = 0u, x4 = 0u;
            memcpy(&b4, prior + i, 4u);
            memcpy(&x4, row + i, 4u);
            __m128i b = _mm_cvtsi32_si128((int)b4);
            __m128i x = _mm_cvtsi32_si128((int)x4);
            __m128i avg = _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), ones));
            a = _mm_add_epi8(x, avg);
            uint32_t out4 = (uint32_t)_mm_cvtsi128_si32(a);
            memcpy(row + i, &out4, 4u);
        }
    } else if (bpp == 8u) {
        uint64_t prev8 = 0ull;
        memcpy(&prev8, row, 8u);
        __m128i a = _mm_cvtsi64_si128((long long)prev8);
        for (; i + 8u <= n; i += 8u) {
            uint64_t b8 = 0ull, x8 = 0ull;
            memcpy(&b8, prior + i, 8u);
            memcpy(&x8, row + i, 8u);
            __m128i b = _mm_cvtsi64_si128((long long)b8);
            __m128i x = _mm_cvtsi64_si128((long long)x8);
            __m128i avg = _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), ones));
            a = _mm_add_epi8(x, avg);
            uint64_t out8 = (uint64_t)_mm_cvtsi128_si64(a);
            memcpy(row + i, &out8, 8u);
        }
    } else if (bpp == 3u) {
        uint32_t prev4 = 0u;
        memcpy(&prev4, row, 3u);
        __m128i a = _mm_cvtsi32_si128((int)prev4);
        for (; i + 4u <= n; i += 3u) {
            uint32_t b4 = 0u, x4 = 0u;
            memcpy(&b4, prior + i, 4u);
            memcpy(&x4, row + i, 4u);
            __m128i b = _mm_cvtsi32_si128((int)b4);
            __m128i x = _mm_cvtsi32_si128((int)x4);
            __m128i avg = _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), ones));
            a = _mm_add_epi8(x, avg);
            uint32_t out4 = (uint32_t)_mm_cvtsi128_si32(a);
            memcpy(row + i, &out4, 3u);
        }
    } else { /* bpp == 6u */
        uint64_t prev8 = 0ull;
        memcpy(&prev8, row, 6u);
        __m128i a = _mm_cvtsi64_si128((long long)prev8);
        for (; i + 8u <= n; i += 6u) {
            uint64_t b8 = 0ull, x8 = 0ull;
            memcpy(&b8, prior + i, 8u);
            memcpy(&x8, row + i, 8u);
            __m128i b = _mm_cvtsi64_si128((long long)b8);
            __m128i x = _mm_cvtsi64_si128((long long)x8);
            __m128i avg = _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), ones));
            a = _mm_add_epi8(x, avg);
            uint64_t out8 = (uint64_t)_mm_cvtsi128_si64(a);
            memcpy(row + i, &out8, 6u);
        }
    }

    for (; i < n; i++) {
        uint32_t avg = ((uint32_t)row[i - bpp] + (uint32_t)prior[i]) >> 1;
        row[i] = (uint8_t)(row[i] + (uint8_t)avg);
    }
}

static TIMG_TARGET_AVX2 inline __m128i paeth_avx2(__m128i a, __m128i b, __m128i c)
{
    __m128i da = _mm_sub_epi16(b, c);
    __m128i db = _mm_sub_epi16(a, c);
    __m128i dc = _mm_add_epi16(da, db);
    __m128i pa = _mm_abs_epi16(da);
    __m128i pb = _mm_abs_epi16(db);
    __m128i pc = _mm_abs_epi16(dc);
    __m128i gt_bc = _mm_cmpgt_epi16(pb, pc);
    __m128i bc = _mm_blendv_epi8(b, c, gt_bc);
    __m128i min_bc = _mm_min_epi16(pb, pc);
    __m128i gt_a = _mm_cmpgt_epi16(pa, min_bc);
    return _mm_blendv_epi8(a, bc, gt_a);
}

static TIMG_TARGET_AVX2 void png_unfilter_paeth_avx2(uint8_t *row, const uint8_t *prior, size_t n, uint32_t bpp)
{
    if (n <= (size_t)bpp || (bpp != 3u && bpp != 4u && bpp != 6u && bpp != 8u)) {
        png_unfilter_paeth_scalar(row, prior, n, bpp);
        return;
    }

    for (size_t i = 0u; i < (size_t)bpp; i++) {
        row[i] = (uint8_t)(row[i] + prior[i]);
    }

    const __m128i mask_ff = _mm_set1_epi16(0x00FF);
    size_t i = (size_t)bpp;
    if (bpp == 4u || bpp == 3u) {
        uint32_t a4 = 0u, c4 = 0u;
        memcpy(&a4, row, (size_t)bpp);
        memcpy(&c4, prior, (size_t)bpp);
        __m128i a = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)a4));
        __m128i c = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)c4));
        for (; i + 4u <= n; i += (size_t)bpp) {
            uint32_t b4 = 0u, x4 = 0u;
            memcpy(&b4, prior + i, 4u);
            memcpy(&x4, row + i, 4u);
            __m128i b = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)b4));
            __m128i x = _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int)x4));
            __m128i pr = paeth_avx2(a, b, c);
            a = _mm_and_si128(_mm_add_epi16(x, pr), mask_ff);
            c = b;
            uint32_t out4 = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(a, a));
            if (bpp == 4u) {
                memcpy(row + i, &out4, 4u);
            } else {
                memcpy(row + i, &out4, 3u);
            }
        }
    } else { /* bpp == 6u || bpp == 8u */
        uint64_t a8 = 0ull, c8 = 0ull;
        memcpy(&a8, row, (size_t)bpp);
        memcpy(&c8, prior, (size_t)bpp);
        __m128i a = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)a8));
        __m128i c = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)c8));
        for (; i + 8u <= n; i += (size_t)bpp) {
            uint64_t b8 = 0ull, x8 = 0ull;
            memcpy(&b8, prior + i, 8u);
            memcpy(&x8, row + i, 8u);
            __m128i b = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)b8));
            __m128i x = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)x8));
            __m128i pr = paeth_avx2(a, b, c);
            a = _mm_and_si128(_mm_add_epi16(x, pr), mask_ff);
            c = b;
            uint64_t out8 = (uint64_t)_mm_cvtsi128_si64(_mm_packus_epi16(a, a));
            if (bpp == 8u) {
                memcpy(row + i, &out8, 8u);
            } else {
                memcpy(row + i, &out8, 6u);
            }
        }
    }

    for (; i < n; i++) {
        uint8_t pr = paeth_pred_scalar((int32_t)row[i - bpp],
                                       (int32_t)prior[i],
                                       (int32_t)prior[i - bpp]);
        row[i] = (uint8_t)(row[i] + pr);
    }
}
#endif /* TIMG_ARCH_X86_64 */

/* ---- 8-row wavefront unfilter (NEON, any whole-byte pixel: 1 to 8 bytes) ------------------------------
 *
 * Paeth is serial along a row (each pixel needs its left neighbour), which caps a one-row kernel at one pixel per
 * dependency chain (~19 cycles on Cortex-X925). But row r only needs row r-1 to be a couple of pixels ahead, so 8
 * rows run as a skewed wavefront: each row has a lane slot of 4 bytes (pixels of 1 to 4 bytes: 4 rows per register,
 * 2 registers) or 8 (6 and 8 bytes, 16-bit RGB and RGBA: 2 rows per register, 4 registers), and slot k of register g
 * holds row r = g * rows-per-register + k at pixel x - 2r. A row's up (b) and up-left (c) are row r-1's results from 2
 * and 3 steps earlier, a one-slot shift of older result registers, so only row 0 reads the previous row from memory,
 * and the registers are independent chains per step. A pixel narrower than its slot leaves the rest unused; a 3-byte
 * pixel moves 4 bytes and a 6-byte one 8, the extra bytes overwritten by the next pixel.
 *
 * Paeth in 8 bits: with s = a - c and t = b - c, pa = |t|, pb = |s|, pc = |s + t|.
 *   same signs, (s >= 0) == (t >= 0): |s + t| = |s| + |t|, so a if |t| <= |s|, else b
 *   opposite signs:                     |s + t| = ||s| - |t||, so a if |s| >= 2|t|, b if |t| >= 2|s|, else c
 * 2|t| saturates at 255 harmlessly: with opposite signs |s| = 255 and |t| >= 128 cannot both hold.
 * The other filters ride the same kernel through per-lane masks: Sub and Avg force "a" (pt = 0) and Avg swaps in
 * (a + b) >> 1; Up makes every candidate b; None makes every candidate 0.
 *
 * raw[r]: row r's filter byte followed by its bytes, readable to raw[r] + 1 + (w + 14) * bpp + 8. prev: the unfiltered
 * row above row 0, readable from prev - 8 to prev + (w + 14) * bpp + 8. dst[r]: writable to dst[r] + (w + 14) * bpp + 8
 * (lanes run on past the row end into that pad). Rows from nrows on go to the scratch row. -1 on a bad filter type. */
#if defined(TIMG_ARCH_ARM64)
#define PNG_W_RROWS 8u

/* lane load / store of lw bytes (1, 2, 4 or 8) at byte offset off of a register (a multiple of lw); off and lw are
 * constants once inlined, so each is one instruction */
static inline __attribute__((always_inline)) uint8x16_t png_w_ld(uint8x16_t x, const uint8_t *p, uint32_t off,
                                                                  uint32_t lw)
{
    if (lw == 1u) {
        switch (off) {
        case 0u: return vld1q_lane_u8(p, x, 0);
        case 4u: return vld1q_lane_u8(p, x, 4);
        case 8u: return vld1q_lane_u8(p, x, 8);
        default: return vld1q_lane_u8(p, x, 12);
        }
    }
    if (lw == 2u) {
        uint16x8_t v = vreinterpretq_u16_u8(x);
        const uint16_t *q = (const uint16_t *)(const void *)p;
        switch (off) {
        case 0u: return vreinterpretq_u8_u16(vld1q_lane_u16(q, v, 0));
        case 4u: return vreinterpretq_u8_u16(vld1q_lane_u16(q, v, 2));
        case 8u: return vreinterpretq_u8_u16(vld1q_lane_u16(q, v, 4));
        default: return vreinterpretq_u8_u16(vld1q_lane_u16(q, v, 6));
        }
    }
    if (lw == 4u) {
        uint32x4_t v = vreinterpretq_u32_u8(x);
        const uint32_t *q = (const uint32_t *)(const void *)p;
        switch (off) {
        case 0u: return vreinterpretq_u8_u32(vld1q_lane_u32(q, v, 0));
        case 4u: return vreinterpretq_u8_u32(vld1q_lane_u32(q, v, 1));
        case 8u: return vreinterpretq_u8_u32(vld1q_lane_u32(q, v, 2));
        default: return vreinterpretq_u8_u32(vld1q_lane_u32(q, v, 3));
        }
    }
    uint64x2_t v = vreinterpretq_u64_u8(x);
    const uint64_t *q = (const uint64_t *)(const void *)p;
    return off == 0u ? vreinterpretq_u8_u64(vld1q_lane_u64(q, v, 0)) : vreinterpretq_u8_u64(vld1q_lane_u64(q, v, 1));
}

static inline __attribute__((always_inline)) void png_w_st(uint8_t *p, uint8x16_t x, uint32_t off, uint32_t lw)
{
    if (lw == 1u) {
        switch (off) {
        case 0u: vst1q_lane_u8(p, x, 0); return;
        case 4u: vst1q_lane_u8(p, x, 4); return;
        case 8u: vst1q_lane_u8(p, x, 8); return;
        default: vst1q_lane_u8(p, x, 12); return;
        }
    }
    if (lw == 2u) {
        uint16x8_t v = vreinterpretq_u16_u8(x);
        uint16_t *q = (uint16_t *)(void *)p;
        switch (off) {
        case 0u: vst1q_lane_u16(q, v, 0); return;
        case 4u: vst1q_lane_u16(q, v, 2); return;
        case 8u: vst1q_lane_u16(q, v, 4); return;
        default: vst1q_lane_u16(q, v, 6); return;
        }
    }
    if (lw == 4u) {
        uint32x4_t v = vreinterpretq_u32_u8(x);
        uint32_t *q = (uint32_t *)(void *)p;
        switch (off) {
        case 0u: vst1q_lane_u32(q, v, 0); return;
        case 4u: vst1q_lane_u32(q, v, 1); return;
        case 8u: vst1q_lane_u32(q, v, 2); return;
        default: vst1q_lane_u32(q, v, 3); return;
        }
    }
    uint64x2_t v = vreinterpretq_u64_u8(x);
    uint64_t *q = (uint64_t *)(void *)p;
    if (off == 0u) {
        vst1q_lane_u64(q, v, 0);
    } else {
        vst1q_lane_u64(q, v, 1);
    }
}

/* lw bytes at p in every lane of that width (only the top lane slot is used) */
static inline __attribute__((always_inline)) uint8x16_t png_w_dup(const uint8_t *p, uint32_t lw)
{
    if (lw == 1u) {
        return vld1q_dup_u8(p);
    }
    if (lw == 2u) {
        return vreinterpretq_u8_u16(vld1q_dup_u16((const uint16_t *)(const void *)p));
    }
    if (lw == 4u) {
        return vreinterpretq_u8_u32(vld1q_dup_u32((const uint32_t *)(const void *)p));
    }
    return vreinterpretq_u8_u64(vld1q_dup_u64((const uint64_t *)(const void *)p));
}

/* lw: bytes moved per pixel (bpp, with 3 rounded up to 4); a row's lane slot is 4 bytes (lw <= 4: 4 rows per
 * register, 2 registers) or 8 (lw == 8: 2 rows per register, 4 registers) */
static inline __attribute__((always_inline)) int png_unfilter_w8_t(const uint8_t *const *raw_in, const uint8_t *prev,
                                                                   uint8_t *const *dst_in, size_t w, size_t bpp,
                                                                   uint32_t nrows, uint8_t *scratch,
                                                                   const int paeth_only, const uint32_t lw)
{
    const uint32_t sw = lw == 8u ? 8u : 4u, rpr = 16u / sw, ng = PNG_W_RROWS / rpr;
    const uint8_t *raw[PNG_W_RROWS];
    uint8_t *dst[PNG_W_RROWS];
    uint8_t mz[64], mu[64], mn[64], mv[64];
    for (uint32_t r = 0u; r < PNG_W_RROWS; r++) {
        uint32_t ft = 0u;
        if (r < nrows) {
            raw[r] = raw_in[r] + 1;
            dst[r] = dst_in[r];
            ft = raw_in[r][0];
        } else {
            raw[r] = scratch;
            dst[r] = scratch;
        }
        if (ft > 4u) {
            return -1;
        }
        memset(mz + sw * r, (ft == 1u || ft == 3u) ? 0xff : 0, sw);
        memset(mu + sw * r, ft == 2u ? 0xff : 0, sw);
        memset(mn + sw * r, ft == 0u ? 0xff : 0, sw);
        memset(mv + sw * r, ft == 3u ? 0xff : 0, sw);
    }
    uint8x16_t mZ[4], mU[4], mN[4], mAvg[4], mUN[4], o1[4], o2[4], o3[4];
    for (uint32_t g = 0u; g < ng; g++) {
        mZ[g] = vld1q_u8(mz + 16u * g);
        mU[g] = vld1q_u8(mu + 16u * g);
        mN[g] = vld1q_u8(mn + 16u * g);
        mAvg[g] = vld1q_u8(mv + 16u * g);
        mUN[g] = vorrq_u8(mU[g], mN[g]);
        o1[g] = o2[g] = o3[g] = vdupq_n_u8(0);
    }
    const size_t pro = 2u * (PNG_W_RROWS - 1u);   /* steps 0..pro: some row is at x <= 0 */
    const size_t steps = w + pro;
    for (size_t i = 0u; i < steps; i++) {
        uint8x16_t res[4];
        const int prologue = i <= pro;
        for (uint32_t g = 0u; g < ng; g++) {
            uint8x16_t bsrc, csrc;
            if (g == 0u) {
                bsrc = png_w_dup(prev + i * bpp, lw);
                csrc = png_w_dup(prev + i * bpp - bpp, lw);
            } else {
                bsrc = o2[g - 1u];
                csrc = o3[g - 1u];
            }
            uint8x16_t b, c, a = o1[g];
            if (sw == 4u) {
                b = vextq_u8(bsrc, o2[g], 12);
                c = vextq_u8(csrc, o3[g], 12);
            } else {
                b = vextq_u8(bsrc, o2[g], 8);
                c = vextq_u8(csrc, o3[g], 8);
            }
            uint8x16_t x;
            const size_t r0 = rpr * g;
            if (__builtin_expect(prologue, 0)) {
                /* rows not started yet (x < 0) load and store nothing; at x == 0 left and up-left are zero */
                uint8_t ma[16];
                x = vdupq_n_u8(0);
                for (uint32_t k = 0u; k < rpr; k++) {
                    size_t lag = 2u * (r0 + k);
                    memset(ma + sw * k, i > lag ? 0xff : 0, sw);
                    if (i >= lag) {
                        x = png_w_ld(x, raw[r0 + k] + (i - lag) * bpp, sw * k, lw);
                    }
                }
                uint8x16_t m = vld1q_u8(ma);
                a = vandq_u8(a, m);
                c = vandq_u8(c, m);
            } else {
                /* a fresh register each step (dup, then lane inserts): no dependency chain through x */
                x = png_w_dup(raw[r0] + (i - 2u * r0) * bpp, lw);
                for (uint32_t k = 1u; k < rpr; k++) {
                    x = png_w_ld(x, raw[r0 + k] + (i - 2u * (r0 + k)) * bpp, sw * k, lw);
                }
            }
            uint8x16_t pt = vabdq_u8(b, c), st = vcgeq_u8(b, c);
            if (!paeth_only) {
                pt = vbicq_u8(pt, mZ[g]);
            }
            uint8x16_t pt2 = vshrq_n_u8(pt, 1), ptd = vqaddq_u8(pt, pt);
            uint8x16_t xb = vaddq_u8(x, b), xc = vaddq_u8(x, c), xa = vaddq_u8(x, a);
            if (!paeth_only) {
                xc = vbslq_u8(mN[g], x, vbslq_u8(mU[g], xb, xc));
                xb = vbslq_u8(mN[g], x, xb);
                xa = vbslq_u8(mAvg[g], vaddq_u8(x, vhaddq_u8(a, b)), xa);
                xa = vbslq_u8(mUN[g], xb, xa);
            }
            uint8x16_t ps = vabdq_u8(a, c), diff = veorq_u8(vcgeq_u8(a, c), st);   /* s, t of opposite signs */
            uint8x16_t condA = vcgeq_u8(ps, vbslq_u8(diff, ptd, pt));
            uint8x16_t condB = vornq_u8(vcgeq_u8(pt2, ps), diff);                    /* same signs, or |t| >= 2|s| */
            res[g] = vbslq_u8(condA, xa, vbslq_u8(condB, xb, xc));
            if (__builtin_expect(prologue, 0)) {
                for (uint32_t k = 0u; k < rpr; k++) {
                    size_t lag = 2u * (r0 + k);
                    if (i >= lag) {
                        png_w_st(dst[r0 + k] + (i - lag) * bpp, res[g], sw * k, lw);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < rpr; k++) {
                    png_w_st(dst[r0 + k] + (i - 2u * (r0 + k)) * bpp, res[g], sw * k, lw);
                }
            }
        }
        for (uint32_t g = 0u; g < ng; g++) {
            o3[g] = o2[g];
            o2[g] = o1[g];
            o1[g] = res[g];
        }
    }
    return 0;
}

/* bpp 1..8 (whole bytes: 8- and 16-bit samples) */
static int png_unfilter_w8_neon(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w,
                                size_t bpp, uint32_t nrows, uint8_t *scratch)
{
    int paeth = nrows == PNG_W_RROWS;
    for (uint32_t r = 0u; r < nrows; r++) {
        paeth &= raw[r][0] == 4u;
    }
    uint32_t lw = bpp <= 2u ? (uint32_t)bpp : bpp <= 4u ? 4u : 8u;
    switch (lw) {
    case 1u: return paeth ? png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 1u)
                          : png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 1u);
    case 2u: return paeth ? png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 2u)
                          : png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 2u);
    case 4u: return paeth ? png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 4u)
                          : png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 4u);
    default: return paeth ? png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 8u)
                          : png_unfilter_w8_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 8u);
    }
}
#endif /* TIMG_ARCH_ARM64 */

/* ---- the same 8-row wavefront for x86-64 (SSE4.1 ops, compiled for the AVX2 tier) ------------------------
 * A lane-for-lane port of png_unfilter_w8_t above: unsigned |x - y| as two saturating subtractions, x >= y as
 * max(x, y) == x, floor((x + y) / 2) as the rounding average less the carried-out low bit. Same buffer contract. */
#if defined(TIMG_ARCH_X86_64)
#define PNG_W_RROWS 8u

/* lw bytes (1, 2, 4 or 8) at p in every lane of that width */
static TIMG_TARGET_AVX2 inline __attribute__((always_inline)) __m128i png_wx_dup(const uint8_t *p, uint32_t lw)
{
    if (lw == 1u) {
        return _mm_set1_epi8((char)p[0]);
    }
    if (lw == 2u) {
        int16_t v;
        memcpy(&v, p, 2u);
        return _mm_set1_epi16(v);
    }
    if (lw == 4u) {
        int32_t v;
        memcpy(&v, p, 4u);
        return _mm_set1_epi32(v);
    }
    int64_t v;
    memcpy(&v, p, 8u);
    return _mm_set1_epi64x(v);
}

/* insert lw bytes from p at byte offset off (a multiple of lw); constants once inlined */
static TIMG_TARGET_AVX2 inline __attribute__((always_inline)) __m128i png_wx_ins(__m128i x, const uint8_t *p,
                                                                                 uint32_t off, uint32_t lw)
{
    if (lw == 1u) {
        int v = p[0];
        switch (off) {
        case 0u: return _mm_insert_epi8(x, v, 0);
        case 4u: return _mm_insert_epi8(x, v, 4);
        case 8u: return _mm_insert_epi8(x, v, 8);
        default: return _mm_insert_epi8(x, v, 12);
        }
    }
    if (lw == 2u) {
        uint16_t v;
        memcpy(&v, p, 2u);
        switch (off) {
        case 0u: return _mm_insert_epi16(x, v, 0);
        case 4u: return _mm_insert_epi16(x, v, 2);
        case 8u: return _mm_insert_epi16(x, v, 4);
        default: return _mm_insert_epi16(x, v, 6);
        }
    }
    if (lw == 4u) {
        int32_t v;
        memcpy(&v, p, 4u);
        switch (off) {
        case 0u: return _mm_insert_epi32(x, v, 0);
        case 4u: return _mm_insert_epi32(x, v, 1);
        case 8u: return _mm_insert_epi32(x, v, 2);
        default: return _mm_insert_epi32(x, v, 3);
        }
    }
    int64_t v;
    memcpy(&v, p, 8u);
    return off == 0u ? _mm_insert_epi64(x, v, 0) : _mm_insert_epi64(x, v, 1);
}

static TIMG_TARGET_AVX2 inline __attribute__((always_inline)) void png_wx_st(uint8_t *p, __m128i v, uint32_t off,
                                                                             uint32_t lw)
{
    if (lw == 1u) {
        int x;
        switch (off) {
        case 0u: x = _mm_extract_epi8(v, 0); break;
        case 4u: x = _mm_extract_epi8(v, 4); break;
        case 8u: x = _mm_extract_epi8(v, 8); break;
        default: x = _mm_extract_epi8(v, 12); break;
        }
        p[0] = (uint8_t)x;
        return;
    }
    if (lw == 2u) {
        uint16_t x;
        switch (off) {
        case 0u: x = (uint16_t)_mm_extract_epi16(v, 0); break;
        case 4u: x = (uint16_t)_mm_extract_epi16(v, 2); break;
        case 8u: x = (uint16_t)_mm_extract_epi16(v, 4); break;
        default: x = (uint16_t)_mm_extract_epi16(v, 6); break;
        }
        memcpy(p, &x, 2u);
        return;
    }
    if (lw == 4u) {
        int32_t x;
        switch (off) {
        case 0u: x = _mm_cvtsi128_si32(v); break;
        case 4u: x = _mm_extract_epi32(v, 1); break;
        case 8u: x = _mm_extract_epi32(v, 2); break;
        default: x = _mm_extract_epi32(v, 3); break;
        }
        memcpy(p, &x, 4u);
        return;
    }
    int64_t x = off == 0u ? _mm_cvtsi128_si64(v) : _mm_extract_epi64(v, 1);
    memcpy(p, &x, 8u);
}

static TIMG_TARGET_AVX2 inline __m128i png_wx_abd(__m128i x, __m128i y)
{
    return _mm_or_si128(_mm_subs_epu8(x, y), _mm_subs_epu8(y, x));
}

static TIMG_TARGET_AVX2 inline __m128i png_wx_cge(__m128i x, __m128i y)
{
    return _mm_cmpeq_epi8(_mm_max_epu8(x, y), x);
}

static TIMG_TARGET_AVX2 inline __attribute__((always_inline)) int
png_unfilter_w8x_t(const uint8_t *const *raw_in, const uint8_t *prev, uint8_t *const *dst_in, size_t w, size_t bpp,
                   uint32_t nrows, uint8_t *scratch, const int paeth_only, const uint32_t lw)
{
    const uint32_t sw = lw == 8u ? 8u : 4u, rpr = 16u / sw, ng = PNG_W_RROWS / rpr;
    const uint8_t *raw[PNG_W_RROWS];
    uint8_t *dst[PNG_W_RROWS];
    uint8_t mz[64], mu[64], mn[64], mv[64];
    for (uint32_t r = 0u; r < PNG_W_RROWS; r++) {
        uint32_t ft = 0u;
        if (r < nrows) {
            raw[r] = raw_in[r] + 1;
            dst[r] = dst_in[r];
            ft = raw_in[r][0];
        } else {
            raw[r] = scratch;
            dst[r] = scratch;
        }
        if (ft > 4u) {
            return -1;
        }
        memset(mz + sw * r, (ft == 1u || ft == 3u) ? 0xff : 0, sw);
        memset(mu + sw * r, ft == 2u ? 0xff : 0, sw);
        memset(mn + sw * r, ft == 0u ? 0xff : 0, sw);
        memset(mv + sw * r, ft == 3u ? 0xff : 0, sw);
    }
    const __m128i ones = _mm_set1_epi8(-1), lo7 = _mm_set1_epi8(0x7f), one = _mm_set1_epi8(1);
    __m128i mZ[4], mU[4], mN[4], mAvg[4], mUN[4], o1[4], o2[4], o3[4];
    for (uint32_t g = 0u; g < ng; g++) {
        mZ[g] = _mm_loadu_si128((const __m128i *)(const void *)(mz + 16u * g));
        mU[g] = _mm_loadu_si128((const __m128i *)(const void *)(mu + 16u * g));
        mN[g] = _mm_loadu_si128((const __m128i *)(const void *)(mn + 16u * g));
        mAvg[g] = _mm_loadu_si128((const __m128i *)(const void *)(mv + 16u * g));
        mUN[g] = _mm_or_si128(mU[g], mN[g]);
        o1[g] = o2[g] = o3[g] = _mm_setzero_si128();
    }
    const size_t pro = 2u * (PNG_W_RROWS - 1u);
    const size_t steps = w + pro;
    for (size_t i = 0u; i < steps; i++) {
        __m128i res[4];
        const int prologue = i <= pro;
        for (uint32_t g = 0u; g < ng; g++) {
            __m128i bsrc, csrc;
            if (g == 0u) {
                bsrc = png_wx_dup(prev + i * bpp, lw);
                csrc = png_wx_dup(prev + i * bpp - bpp, lw);
            } else {
                bsrc = o2[g - 1u];
                csrc = o3[g - 1u];
            }
            __m128i b, c, a = o1[g];
            if (sw == 4u) {
                b = _mm_alignr_epi8(o2[g], bsrc, 12);
                c = _mm_alignr_epi8(o3[g], csrc, 12);
            } else {
                b = _mm_alignr_epi8(o2[g], bsrc, 8);
                c = _mm_alignr_epi8(o3[g], csrc, 8);
            }
            __m128i x;
            const size_t r0 = rpr * g;
            if (__builtin_expect(prologue, 0)) {
                uint8_t ma[16];
                x = _mm_setzero_si128();
                for (uint32_t k = 0u; k < rpr; k++) {
                    size_t lag = 2u * (r0 + k);
                    memset(ma + sw * k, i > lag ? 0xff : 0, sw);
                    if (i >= lag) {
                        x = png_wx_ins(x, raw[r0 + k] + (i - lag) * bpp, sw * k, lw);
                    }
                }
                __m128i m = _mm_loadu_si128((const __m128i *)(const void *)ma);
                a = _mm_and_si128(a, m);
                c = _mm_and_si128(c, m);
            } else {
                x = png_wx_dup(raw[r0] + (i - 2u * r0) * bpp, lw);
                for (uint32_t k = 1u; k < rpr; k++) {
                    x = png_wx_ins(x, raw[r0 + k] + (i - 2u * (r0 + k)) * bpp, sw * k, lw);
                }
            }
            __m128i pt = png_wx_abd(b, c), st = png_wx_cge(b, c);
            if (!paeth_only) {
                pt = _mm_andnot_si128(mZ[g], pt);
            }
            __m128i pt2 = _mm_and_si128(_mm_srli_epi16(pt, 1), lo7), ptd = _mm_adds_epu8(pt, pt);
            __m128i xb = _mm_add_epi8(x, b), xc = _mm_add_epi8(x, c), xa = _mm_add_epi8(x, a);
            if (!paeth_only) {
                __m128i avg = _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), one));
                xc = _mm_blendv_epi8(_mm_blendv_epi8(xc, xb, mU[g]), x, mN[g]);
                xb = _mm_blendv_epi8(xb, x, mN[g]);
                xa = _mm_blendv_epi8(xa, _mm_add_epi8(x, avg), mAvg[g]);
                xa = _mm_blendv_epi8(xa, xb, mUN[g]);
            }
            __m128i ps = png_wx_abd(a, c), diff = _mm_xor_si128(png_wx_cge(a, c), st);
            __m128i condA = png_wx_cge(ps, _mm_blendv_epi8(pt, ptd, diff));
            __m128i condB = _mm_or_si128(png_wx_cge(pt2, ps), _mm_xor_si128(diff, ones));
            res[g] = _mm_blendv_epi8(_mm_blendv_epi8(xc, xb, condB), xa, condA);
            if (__builtin_expect(prologue, 0)) {
                for (uint32_t k = 0u; k < rpr; k++) {
                    size_t lag = 2u * (r0 + k);
                    if (i >= lag) {
                        png_wx_st(dst[r0 + k] + (i - lag) * bpp, res[g], sw * k, lw);
                    }
                }
            } else {
                for (uint32_t k = 0u; k < rpr; k++) {
                    png_wx_st(dst[r0 + k] + (i - 2u * (r0 + k)) * bpp, res[g], sw * k, lw);
                }
            }
        }
        for (uint32_t g = 0u; g < ng; g++) {
            o3[g] = o2[g];
            o2[g] = o1[g];
            o1[g] = res[g];
        }
    }
    return 0;
}

/* One function per instance (p: all rows Paeth, g: any filters; lane width 1, 2, 4 or 8 bytes). Inlined together
 * into one dispatcher, the compiler built slower code for the 4-byte ones (8-bit RGB and RGBA) on x86-64: about 1%
 * more decode time than master's kernel there, up to 3% on some images. */
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_p1(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 1u);
}
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_p2(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 2u);
}
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_p4(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 4u);
}
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_p8(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 1, 8u);
}
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_g1(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 1u);
}
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_g2(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 2u);
}
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_g4(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 4u);
}
static TIMG_TARGET_AVX2 __attribute__((noinline)) int
png_unfilter_w8x_g8(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst, size_t w, size_t bpp,
                     uint32_t nrows, uint8_t *scratch)
{
    return png_unfilter_w8x_t(raw, prev, dst, w, bpp, nrows, scratch, 0, 8u);
}

/* bpp 1..8 (whole bytes: 8- and 16-bit samples) */
static TIMG_TARGET_AVX2 int png_unfilter_w8_avx2(const uint8_t *const *raw, const uint8_t *prev, uint8_t *const *dst,
                                                 size_t w, size_t bpp, uint32_t nrows, uint8_t *scratch)
{
    int paeth = nrows == PNG_W_RROWS;
    for (uint32_t r = 0u; r < nrows; r++) {
        paeth &= raw[r][0] == 4u;
    }
    uint32_t lw = bpp <= 2u ? (uint32_t)bpp : bpp <= 4u ? 4u : 8u;
    switch (lw) {
    case 1u: return paeth ? png_unfilter_w8x_p1(raw, prev, dst, w, bpp, nrows, scratch)
                          : png_unfilter_w8x_g1(raw, prev, dst, w, bpp, nrows, scratch);
    case 2u: return paeth ? png_unfilter_w8x_p2(raw, prev, dst, w, bpp, nrows, scratch)
                          : png_unfilter_w8x_g2(raw, prev, dst, w, bpp, nrows, scratch);
    case 4u: return paeth ? png_unfilter_w8x_p4(raw, prev, dst, w, bpp, nrows, scratch)
                          : png_unfilter_w8x_g4(raw, prev, dst, w, bpp, nrows, scratch);
    default: return paeth ? png_unfilter_w8x_p8(raw, prev, dst, w, bpp, nrows, scratch)
                          : png_unfilter_w8x_g8(raw, prev, dst, w, bpp, nrows, scratch);
    }
}
#endif /* TIMG_ARCH_X86_64 */

static int png_unfilter(uint32_t tier, uint8_t *row, const uint8_t *prior,
                        size_t n, uint32_t bpp, uint8_t ftype)
{
    switch (ftype) {
    case 0u: /* None */
        return 0;

    case 1u: /* Sub */
#if defined(TIMG_ARCH_ARM64)
        if (tier == TOKS_IMG_TIER_NEON) {
            png_unfilter_sub_neon(row, n, bpp);
            return 0;
        }
#elif defined(TIMG_ARCH_X86_64)
        if (tier == TOKS_IMG_TIER_AVX2) {
            png_unfilter_sub_avx2(row, n, bpp);
            return 0;
        }
#else
        (void)tier;
#endif
        png_unfilter_sub_scalar(row, n, bpp);
        return 0;

    case 2u: /* Up */
#if defined(TIMG_ARCH_ARM64)
        if (tier == TOKS_IMG_TIER_NEON) {
            png_unfilter_up_neon(row, prior, n);
            return 0;
        }
#elif defined(TIMG_ARCH_X86_64)
        if (tier == TOKS_IMG_TIER_AVX2) {
            png_unfilter_up_avx2(row, prior, n);
            return 0;
        }
#endif
        png_unfilter_up_scalar(row, prior, n);
        return 0;

    case 3u: /* Avg */
#if defined(TIMG_ARCH_ARM64)
        if (tier == TOKS_IMG_TIER_NEON) {
            png_unfilter_avg_neon(row, prior, n, bpp);
            return 0;
        }
#elif defined(TIMG_ARCH_X86_64)
        if (tier == TOKS_IMG_TIER_AVX2) {
            png_unfilter_avg_avx2(row, prior, n, bpp);
            return 0;
        }
#endif
        png_unfilter_avg_scalar(row, prior, n, bpp);
        return 0;

    case 4u: /* Paeth */
#if defined(TIMG_ARCH_ARM64)
        if (tier == TOKS_IMG_TIER_NEON) {
            png_unfilter_paeth_neon(row, prior, n, bpp);
            return 0;
        }
#elif defined(TIMG_ARCH_X86_64)
        if (tier == TOKS_IMG_TIER_AVX2) {
            png_unfilter_paeth_avx2(row, prior, n, bpp);
            return 0;
        }
#endif
        png_unfilter_paeth_scalar(row, prior, n, bpp);
        return 0;

    default:
        return -1;
    }
}

/* ---- Row unpacker (all 15 PNG ctype/depth pairs -> exact PIL raster layout) -------------------------- */

static void png_unpack(const png_kind *k, const uint8_t *src, uint8_t *dst_row,
                       uint32_t pw, uint32_t x0, uint32_t xstep)
{
    if (pw == 0u) {
        return;
    }
    uint32_t obpp = k->obpp;
    uint8_t *dst = dst_row + (uint64_t)x0 * (uint64_t)obpp;
    uint64_t dstep = (uint64_t)xstep * (uint64_t)obpp;

    if (k->sub != 0u && xstep == 1u && pw >= 8u) {
        /* whole source bytes with constant shifts (one loop per depth, which the compiler vectorizes); the
         * generic loop below finishes the last partial byte */
        uint32_t mul = k->mul, ppb = 8u / k->depth, nb = pw / ppb;
        if (k->depth == 1u) {
            for (uint32_t j = 0u; j < nb; j++) {
                uint32_t b = src[j];
                for (uint32_t u = 0u; u < 8u; u++) {
                    dst[8u * j + u] = (uint8_t)(((b >> (7u - u)) & 1u) * mul);
                }
            }
        } else if (k->depth == 2u) {
            for (uint32_t j = 0u; j < nb; j++) {
                uint32_t b = src[j];
                for (uint32_t u = 0u; u < 4u; u++) {
                    dst[4u * j + u] = (uint8_t)(((b >> (6u - 2u * u)) & 3u) * mul);
                }
            }
        } else {
            for (uint32_t j = 0u; j < nb; j++) {
                uint32_t b = src[j];
                dst[2u * j] = (uint8_t)((b >> 4) * mul);
                dst[2u * j + 1u] = (uint8_t)((b & 15u) * mul);
            }
        }
        if (nb * ppb == pw) {
            return;
        }
        src += nb;
        dst += (size_t)nb * ppb;
        pw -= nb * ppb;
    }
    if (k->sub != 0u) {
        uint32_t depth = k->depth;
        uint32_t mul = k->mul;
        uint32_t mask = (1u << depth) - 1u;
        uint32_t bitpos = 0u;
        for (uint32_t x = 0u; x < pw; x++) {
            uint32_t byte_v = src[bitpos >> 3];
            uint32_t shift = 8u - depth - (bitpos & 7u);
            uint32_t sample = (byte_v >> shift) & mask;
            *dst = (uint8_t)(sample * mul);
            dst += dstep;
            bitpos += depth;
        }
        return;
    }

    if (k->ident != 0u && xstep == 1u) {
        memcpy(dst, src, (size_t)((uint64_t)pw * (uint64_t)obpp));
        return;
    }
    /* 16-bit RGB / RGBA to 8 bits: every sample's high byte, i.e. every even byte (one strided loop the compiler
     * vectorizes); 16-bit gray to I;16: each big-endian sample byte-swapped */
    if (xstep == 1u && k->depth == 16u && (k->ctype == 2u || k->ctype == 6u)) {
        size_t n = (size_t)pw * obpp;
        for (size_t i = 0u; i < n; i++) {
            dst[i] = src[2u * i];
        }
        return;
    }
    if (xstep == 1u && k->depth == 16u && k->ctype == 0u) {
        for (size_t i = 0u; i < (size_t)pw; i++) {
            dst[2u * i] = src[2u * i + 1u];
            dst[2u * i + 1u] = src[2u * i];
        }
        return;
    }

    uint32_t ibpp = k->ibpp;
    for (uint32_t x = 0u; x < pw; x++) {
        for (uint32_t c = 0u; c < obpp; c++) {
            dst[c] = src[k->sel[c]];
        }
        src += ibpp;
        dst += dstep;
    }
}

/* ---- Pass geometry helper ---------------------------------------------------------------------------- */

static int png_calc_pass(const uint8_t pass[4], uint32_t w, uint32_t h, uint32_t bits_pp,
                         uint32_t *pw_out, uint32_t *ph_out, uint64_t *prb_out)
{
    uint32_t xs = pass[0];
    uint32_t ys = pass[1];
    uint32_t xstep = pass[2];
    uint32_t ystep = pass[3];

    uint32_t pw = (w > xs) ? ((w - xs + xstep - 1u) / xstep) : 0u;
    uint32_t ph = (h > ys) ? ((h - ys + ystep - 1u) / ystep) : 0u;
    uint64_t prb = ((uint64_t)pw * (uint64_t)bits_pp + 7ull) >> 3;

    *pw_out = pw;
    *ph_out = ph;
    *prb_out = prb;
    return (pw > 0u && ph > 0u) ? 1 : 0;
}

/* ---- Decoder state & chunk helpers (tRNS, PLTE, post-IDAT walk) -------------------------------------- */

typedef struct png_meta {
    const uint8_t  *ihdr;
    const png_kind *kind;
    const uint8_t  *plte;
    uint64_t        plte_len;
    const uint8_t  *trns;
    uint64_t        trns_len;
    uint32_t        has_pal_trns;
    uint32_t        w;
    uint32_t        h;
    uint32_t        lace;
    uint32_t        bits_pp;
    uint32_t        fbpp;
    uint64_t        pitch;
} png_meta;

static int png_apply_trns(png_meta *m, toks_img_raw *out, const uint8_t *data, uint32_t clen)
{
    if (m->ihdr == NULL) {
        return 0;
    }
    uint32_t ctype = m->kind->ctype;
    if (ctype == 3u) {
        m->trns = data;
        m->trns_len = clen;
        m->has_pal_trns = 1u;
        out->has_trns = 1u;
        return 0;
    }
    if (ctype == 0u) {
        if (clen < 2u) {
            return -1;
        }
        uint32_t v = timg_be16(data);
        if (m->kind->depth == 1u) {
            v = (v != 0u) ? 255u : 0u;
        }
        out->trns_v = v;
        out->has_trns = 1u;
        return 0;
    }
    if (ctype == 2u) {
        if (clen < 6u) {
            return -1;
        }
        return 0;
    }
    return 0;
}

static int png_build_pal(const png_meta *m, toks_img_raw *out)
{
    if (m->kind->mode != TOKS_IMG_MODE_P) {
        return 0;
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        out->pal[i * 4u + 0u] = 0u;
        out->pal[i * 4u + 1u] = 0u;
        out->pal[i * 4u + 2u] = 0u;
        out->pal[i * 4u + 3u] = 255u;
    }

    uint64_t entries = m->plte_len / 3ull;
    if (entries > 256ull) {
        return -1;
    }
    if (m->plte != NULL) {
        for (uint64_t i = 0u; i < entries; i++) {
            out->pal[i * 4u + 0u] = m->plte[i * 3u + 0u];
            out->pal[i * 4u + 1u] = m->plte[i * 3u + 1u];
            out->pal[i * 4u + 2u] = m->plte[i * 3u + 2u];
        }
    }

    if (m->has_pal_trns == 0u) {
        return 0;
    }

    /* Check Pillow's "simple" tRNS regex: ^\xff*\x00\xff*\n?$ */
    const uint8_t *t = m->trns;
    uint64_t n = m->trns_len;
    uint64_t d = 0u;
    while (d < n && t[d] == 0xFFu) {
        d++;
    }
    if (d < n && t[d] == 0x00u) {
        uint64_t idx = d;
        d++;
        while (d < n && t[d] == 0xFFu) {
            d++;
        }
        if (d == n || (d + 1u == n && t[d] == 0x0Au)) {
            if (idx >= 256ull) {
                return -1;
            }
            out->pal[idx * 4u + 3u] = 0u;
            return 0;
        }
    }

    /* Byte-array form */
    if (n > 256ull) {
        return -1;
    }
    for (uint64_t i = 0u; i < n; i++) {
        out->pal[i * 4u + 3u] = t[i];
    }
    return 0;
}

static int png_is_cid(const uint8_t tag[4])
{
    for (uint32_t i = 0u; i < 4u; i++) {
        uint8_t c = tag[i];
        int ok = (c == '_') ||
                 (c >= 'A' && c <= 'Z') ||
                 (c >= 'a' && c <= 'z') ||
                 (c >= '0' && c <= '9');
        if (!ok) {
            return 0;
        }
    }
    return 1;
}

/* ---- Entry point ------------------------------------------------------------------------------------- */

static int png_dec_fast(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, uint64_t pos, uint64_t idat_rem,
                        const png_meta *m, uint8_t *pix);

int64_t timg_dec_png(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, toks_img_raw *out)
{
    if (buf == NULL || out == NULL) {
        return TOKS_IMG_E_ARG;
    }
    memset(out, 0, sizeof(*out));

    uint32_t tier = (ctx != NULL) ? ctx->tier : TOKS_IMG_TIER_SCALAR;
    if (len < 8ull || memcmp(buf, k_png_sig, 8u) != 0) {
        return TOKS_IMG_E_FORMAT;
    }

    png_meta m;
    memset(&m, 0, sizeof(m));

    uint64_t pos = 8ull;
    uint64_t idat_rem = 0ull;
    int have_idat = 0;

    /* ---- Walk chunks up to the first IDAT (CRC verified on every pre-IDAT chunk) ---- */
    while (1) {
        if (len - pos < 8ull) {
            goto fail_format;
        }
        uint32_t clen = timg_be32(buf + pos);
        uint32_t tag = timg_be32(buf + pos + 4u);

        if (tag == PNG_TAG('I', 'D', 'A', 'T')) {
            have_idat = 1;
            pos += 8ull;
            idat_rem = (uint64_t)clen;
            break;
        }

        /* Non-IDAT chunks before first IDAT: length < 2^31, full body + CRC present */
        if ((clen & 0x80000000u) != 0u || (uint64_t)clen + 12ull > len - pos) {
            goto fail_format;
        }
        uint32_t got_crc = png_crc32(buf + pos + 4u, (size_t)((uint64_t)clen + 4ull));
        uint32_t exp_crc = timg_be32(buf + pos + 8u + clen);
        if (got_crc != exp_crc) {
            goto fail_format;
        }

        const uint8_t *cdata = buf + pos + 8u;
        if (tag == PNG_TAG('I', 'E', 'N', 'D') || tag == PNG_TAG('f', 'd', 'A', 'T')) {
            goto fail_format;
        } else if (tag == PNG_TAG('I', 'H', 'D', 'R')) {
            if (clen < 13u) {
                goto fail_format;
            }
            if (m.ihdr != NULL) {
                if (memcmp(cdata, m.ihdr, 13u) != 0) {
                    goto fail_format;
                }
            } else {
                uint32_t w = timg_be32(cdata);
                uint32_t h = timg_be32(cdata + 4u);
                if (w == 0u || h == 0u || (w & 0x80000000u) != 0u || (h & 0x80000000u) != 0u) {
                    goto fail_format;
                }
                if ((uint64_t)w * (uint64_t)h > TOKS_IMG_MAX_PIXELS) {
                    memset(out, 0, sizeof(*out));
                    return TOKS_IMG_E_LIMIT;
                }
                if (cdata[11] != 0u) { /* filter method must be 0; compression byte unread as in PIL */
                    goto fail_format;
                }
                uint8_t depth = cdata[8];
                uint8_t ctype = cdata[9];
                const png_kind *found = NULL;
                for (size_t i = 0u; i < 15u; i++) {
                    if (k_png_kinds[i].ctype == ctype && k_png_kinds[i].depth == depth) {
                        found = &k_png_kinds[i];
                        break;
                    }
                }
                if (found == NULL) {
                    goto fail_format;
                }
                m.ihdr = cdata;
                m.kind = found;
                m.w = w;
                m.h = h;
                m.lace = (cdata[12] != 0u) ? 1u : 0u;
                m.bits_pp = (uint32_t)k_png_chan[ctype] * (uint32_t)depth;
                m.fbpp = (m.bits_pp >= 8u) ? (m.bits_pp >> 3) : 1u;
                m.pitch = (uint64_t)w * (uint64_t)found->obpp;
            }
        } else if (tag == PNG_TAG('P', 'L', 'T', 'E')) {
            if (m.kind != NULL && m.kind->mode == TOKS_IMG_MODE_P) {
                m.plte = cdata;
                m.plte_len = (uint64_t)clen;
            }
        } else if (tag == PNG_TAG('t', 'R', 'N', 'S')) {
            if (png_apply_trns(&m, out, cdata, clen) != 0) {
                goto fail_format;
            }
        } else if (tag == PNG_TAG('f', 'c', 'T', 'L')) {
            if (clen < 26u || m.ihdr == NULL) {
                goto fail_format;
            }
            uint32_t fw = timg_be32(cdata + 4u);
            uint32_t fh = timg_be32(cdata + 8u);
            uint32_t fx = timg_be32(cdata + 12u);
            uint32_t fy = timg_be32(cdata + 16u);
            if (fw != m.w || fh != m.h || fx != 0u || fy != 0u) {
                memset(out, 0, sizeof(*out));
                return TOKS_IMG_E_UNSUPPORTED;
            }
        }

        pos += (uint64_t)clen + 12ull;
    }

    if (!have_idat || m.ihdr == NULL) {
        goto fail_format;
    }
    if (png_build_pal(&m, out) != 0) {
        goto fail_format;
    }

    /* ---- Allocate row buffers, zeroed output raster, and streaming inflater ---- */
    uint64_t row_max = ((uint64_t)m.w * (uint64_t)m.bits_pp + 7ull) >> 3;
    if (row_max > (uint64_t)SIZE_MAX - 1ull ||
        m.pitch > (uint64_t)SIZE_MAX / (uint64_t)m.h) {
        memset(out, 0, sizeof(*out));
        return TOKS_IMG_E_NOMEM;
    }

    uint8_t  *curb = NULL;
    uint8_t  *prvb = NULL;
    uint8_t  *pix  = NULL;
    timg_inf *inf  = NULL;
    int64_t   err  = 0;

    curb = (uint8_t *)calloc(1u, (size_t)(row_max + 1ull));
    prvb = (uint8_t *)calloc(1u, (size_t)(row_max + 1ull));
    pix  = (uint8_t *)calloc((size_t)m.h, (size_t)m.pitch);
    inf  = (timg_inf *)malloc(sizeof(timg_inf));
    if (curb == NULL || prvb == NULL || pix == NULL || inf == NULL) {
        err = TOKS_IMG_E_NOMEM;
        goto cleanup;
    }
    timg_inf_init(inf);

    /* Non-interlaced: try the fast source; on anything it does not vouch for, the raster is cleared and the exact
     * per-row loop below decodes it instead. */
    if (m.lace == 0u) {
        if (png_dec_fast(ctx, buf, len, pos, idat_rem, &m, pix) == 0) {
            goto post_idat;
        }
        memset(pix, 0, (size_t)m.h * (size_t)m.pitch);
    }

    const uint8_t (*passes)[4] = (m.lace != 0u) ? k_pass_adam7 : k_pass_one;
    uint32_t npass = (m.lace != 0u) ? 7u : 1u;
    uint32_t pidx = 0u;
    uint32_t y = 0u;
    uint64_t last_out = 0ull;
    uint32_t pw = 0u, ph = 0u;
    uint64_t prb = 0ull;
    (void)png_calc_pass(passes[0], m.w, m.h, m.bits_pp, &pw, &ph, &prb);

    /* ---- Feed IDAT/DDAT in <= 64 KiB slices, one inflate call per row ---- */
    const uint8_t *in_ptr = NULL;
    size_t avail_in = 0u;

    for (;;) {
        while (avail_in == 0u) {
            if (idat_rem == 0u) {
                /* Skip unread 4-byte CRC of spent chunk, then read next 8-byte header */
                if (len - pos < 12ull) {
                    err = TOKS_IMG_E_FORMAT;
                    goto cleanup;
                }
                pos += 4ull;
                uint32_t next_len = timg_be32(buf + pos);
                uint32_t next_tag = timg_be32(buf + pos + 4u);
                if (next_tag != PNG_TAG('I', 'D', 'A', 'T') &&
                    next_tag != PNG_TAG('D', 'D', 'A', 'T')) {
                    err = TOKS_IMG_E_FORMAT;
                    goto cleanup;
                }
                pos += 8ull;
                idat_rem = (uint64_t)next_len;
                continue;
            }

            uint64_t take = (idat_rem > 65536ull) ? 65536ull : idat_rem;
            idat_rem -= take; /* Pillow counts what it requested */
            uint64_t rem_file = len - pos;
            if (take > rem_file) {
                take = rem_file;
            }
            if (take == 0ull) {
                err = TOKS_IMG_E_FORMAT;
                goto cleanup;
            }
            in_ptr = buf + pos;
            avail_in = (size_t)take;
            pos += take;
        }

        uint8_t *out_ptr = curb + last_out;
        size_t avail_out = (size_t)(prb + 1ull - last_out);
        int rc = timg_inf_step(inf, &in_ptr, &avail_in, &out_ptr, &avail_out);
        if (rc < 0) {
            err = TOKS_IMG_E_FORMAT;
            goto cleanup;
        }
        if (avail_out > 0u) {
            last_out = prb + 1ull - (uint64_t)avail_out;
            if (rc == TIMG_INF_OK) {
                avail_in = 0u; /* row needs next input block */
                continue;
            }
            /* Stream ended mid-row -> truncated */
            err = TOKS_IMG_E_FORMAT;
            goto cleanup;
        }

        /* Full row inflated: unfilter in place and unpack to raster */
        if (png_unfilter(tier, curb + 1, prvb + 1, (size_t)prb, m.fbpp, curb[0]) != 0) {
            err = TOKS_IMG_E_FORMAT;
            goto cleanup;
        }

        uint64_t py = (uint64_t)y * (uint64_t)passes[pidx][3] + (uint64_t)passes[pidx][1];
        png_unpack(m.kind, curb + 1, pix + py * m.pitch, pw, passes[pidx][0], passes[pidx][2]);
        last_out = 0ull;
        y++;

        if (y >= ph) {
            int found_pass = 0;
            for (pidx++; pidx < npass; pidx++) {
                if (png_calc_pass(passes[pidx], m.w, m.h, m.bits_pp, &pw, &ph, &prb)) {
                    found_pass = 1;
                    break;
                }
            }
            if (!found_pass) {
                break;
            }
            y = 0u;
            /* Zero curb before swapping with prvb so first row of new pass sees zero prior */
            memset(curb, 0, (size_t)(row_max + 1ull));
        }

        if (rc == TIMG_INF_STREAM_END) {
            /* Clean stream end on a row boundary with rows remaining: rest stay zeroed */
            break;
        }

        uint8_t *tmp = curb;
        curb = prvb;
        prvb = tmp;
    }

    /* ---- Post-IDAT load_end walk for late tRNS (matching Pillow PngImageFile.load_end) ----
     * After the fast source this starts at the end of the first IDAT rather than wherever the exact loop would have
     * stopped; the chunks in between are IDAT / DDAT, which the walk steps over, so it finds the same chunks. */
post_idat:
    {
        uint64_t file_left = len - pos;
        uint64_t skip = (idat_rem < file_left) ? idat_rem : file_left;
        uint64_t p = pos + skip;

        for (;;) {
            if (len - p < 12ull) {
                break;
            }
            p += 4ull; /* unread CRC */
            if (!png_is_cid(buf + p + 4u)) {
                break;
            }
            uint32_t clen = timg_be32(buf + p);
            uint32_t tag = timg_be32(buf + p + 4u);
            p += 8ull;

            if (tag == PNG_TAG('I', 'E', 'N', 'D') ||
                tag == PNG_TAG('I', 'H', 'D', 'R') ||
                tag == PNG_TAG('f', 'c', 'T', 'L')) {
                break;
            }
            if ((uint64_t)clen > len - p) {
                break;
            }
            if (tag == PNG_TAG('t', 'R', 'N', 'S')) {
                if (png_apply_trns(&m, out, buf + p, clen) != 0) {
                    break;
                }
                if (m.kind->mode == TOKS_IMG_MODE_P) {
                    if (png_build_pal(&m, out) != 0) {
                        err = TOKS_IMG_E_FORMAT;
                        goto cleanup;
                    }
                }
            }
            p += (uint64_t)clen;
        }
    }

    out->w = m.w;
    out->h = m.h;
    out->mode = m.kind->mode;
    out->pcore = 0u;
    out->format = TOKS_IMG_FMT_PNG;
    out->rsv = 0u;
    out->pix = pix;
    pix = NULL;

cleanup:
    free(inf);
    free(curb);
    free(prvb);
    free(pix);
    if (err != 0) {
        memset(out, 0, sizeof(*out));
    }
    return err;

fail_format:
    memset(out, 0, sizeof(*out));
    return TOKS_IMG_E_FORMAT;
}

/* ---- Zero-frame-allocation streaming encode hook (non-interlaced 8-bit RGB / RGBA / LA) -------------- */

typedef struct timg_png_stream_state {
    const uint8_t *buf;
    uint64_t       len;
    uint64_t       pos;
    uint64_t       idat_rem;
    const uint8_t *in_ptr;
    size_t         avail_in;
    timg_inf      *inf;
    uint8_t       *curb;
    uint8_t       *prvb;
    uint32_t       tier;
    uint32_t       h;
    uint32_t       fbpp;
    uint32_t       rows_read;
    uint32_t       stream_ended;
    uint64_t       row_bytes;
    int64_t        err;
} timg_png_stream_state;

/* Inflate and unfilter one sequential scanline; copy into dst_row if non-NULL. */
static int64_t timg_png_pull_one_row(timg_png_stream_state *ps, uint8_t *dst_row)
{
    if (ps->err != 0) {
        return ps->err;
    }
    if (ps->rows_read >= ps->h) {
        ps->err = TOKS_IMG_E_FORMAT;
        return TOKS_IMG_E_FORMAT;
    }
    if (ps->stream_ended != 0u) {
        /* Clean stream end on an earlier row boundary: remaining rows stay zeroed. */
        if (dst_row != NULL) {
            memset(dst_row, 0, (size_t)ps->row_bytes);
        }
        ps->rows_read++;
        return 0;
    }

    uint64_t last_out = 0ull;
    uint64_t need_out = ps->row_bytes + 1ull;

    for (;;) {
        while (ps->avail_in == 0u) {
            if (ps->idat_rem == 0u) {
                /* Skip unread 4-byte CRC of spent chunk, then read next 8-byte header */
                if (ps->len - ps->pos < 12ull) {
                    ps->err = TOKS_IMG_E_FORMAT;
                    return TOKS_IMG_E_FORMAT;
                }
                ps->pos += 4ull;
                uint32_t next_len = timg_be32(ps->buf + ps->pos);
                uint32_t next_tag = timg_be32(ps->buf + ps->pos + 4u);
                if (next_tag != PNG_TAG('I', 'D', 'A', 'T') &&
                    next_tag != PNG_TAG('D', 'D', 'A', 'T')) {
                    ps->err = TOKS_IMG_E_FORMAT;
                    return TOKS_IMG_E_FORMAT;
                }
                ps->pos += 8ull;
                ps->idat_rem = (uint64_t)next_len;
                continue;
            }

            uint64_t take = (ps->idat_rem > 65536ull) ? 65536ull : ps->idat_rem;
            ps->idat_rem -= take;
            uint64_t rem_file = ps->len - ps->pos;
            if (take > rem_file) {
                take = rem_file;
            }
            if (take == 0ull) {
                ps->err = TOKS_IMG_E_FORMAT;
                return TOKS_IMG_E_FORMAT;
            }
            ps->in_ptr = ps->buf + ps->pos;
            ps->avail_in = (size_t)take;
            ps->pos += take;
        }

        uint8_t *out_ptr = ps->curb + last_out;
        size_t avail_out = (size_t)(need_out - last_out);
        int rc = timg_inf_step(ps->inf, &ps->in_ptr, &ps->avail_in, &out_ptr, &avail_out);
        if (rc < 0) {
            ps->err = TOKS_IMG_E_FORMAT;
            return TOKS_IMG_E_FORMAT;
        }
        if (avail_out > 0u) {
            last_out = need_out - (uint64_t)avail_out;
            if (rc == TIMG_INF_OK) {
                ps->avail_in = 0u; /* row needs next input block */
                continue;
            }
            /* Stream ended mid-row -> truncated */
            ps->err = TOKS_IMG_E_FORMAT;
            return TOKS_IMG_E_FORMAT;
        }

        /* Full row inflated: unfilter in place */
        if (png_unfilter(ps->tier, ps->curb + 1, ps->prvb + 1,
                         (size_t)ps->row_bytes, ps->fbpp, ps->curb[0]) != 0) {
            ps->err = TOKS_IMG_E_FORMAT;
            return TOKS_IMG_E_FORMAT;
        }

        if (dst_row != NULL) {
            memcpy(dst_row, ps->curb + 1, (size_t)ps->row_bytes);
        }
        ps->rows_read++;

        if (rc == TIMG_INF_STREAM_END) {
            ps->stream_ended = 1u;
        } else {
            uint8_t *tmp = ps->curb;
            ps->curb = ps->prvb;
            ps->prvb = tmp;
        }
        return 0;
    }
}

static int64_t timg_png_next_rows(void *ud, uint8_t *dst, uint32_t max_rows, uint32_t *got_rows)
{
    timg_png_stream_state *ps = (timg_png_stream_state *)ud;
    if (got_rows != NULL) {
        *got_rows = 0u;
    }
    if (ps == NULL || dst == NULL || got_rows == NULL || max_rows == 0u) {
        return TOKS_IMG_E_ARG;
    }
    if (ps->err != 0) {
        return ps->err;
    }
    if (ps->rows_read >= ps->h) {
        ps->err = TOKS_IMG_E_FORMAT;
        return TOKS_IMG_E_FORMAT;
    }

    uint32_t rem = ps->h - ps->rows_read;
    uint32_t want = (max_rows < rem) ? max_rows : rem;
    for (uint32_t r = 0u; r < want; r++) {
        int64_t rc = timg_png_pull_one_row(ps, dst + (uint64_t)r * ps->row_bytes);
        if (rc != 0) {
            return rc;
        }
    }
    *got_rows = want;
    return 0;
}

static int64_t timg_png_drain_rows(timg_png_stream_state *ps)
{
    while (ps->rows_read < ps->h) {
        if (ps->stream_ended != 0u) {
            ps->rows_read = ps->h;
            return 0;
        }
        int64_t rc = timg_png_pull_one_row(ps, NULL);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

/* ---- Fast stream source: whole-stream inflate in a sliding window, 8-row group unfilter ---------------
 *
 * The exact source above steps zlib once per scanline, which is what gives Pillow's edge-case behaviour
 * (truncated streams, data after the last row, a trailer that is never reached). For a well-formed stream all of
 * that is moot, so this source inflates the concatenated IDAT data with timg_pinf into a cache-sized window, checks
 * the Adler-32 as it goes, unfilters 8 rows at a time into a small padded ring and hands rows over from there. It only
 * vouches for a stream it decodes completely: exactly h rows, final block, matching Adler-32, valid filter bytes.
 * Anything else sets bad, and the caller starts over with the exact source, so results and error codes are those of
 * the exact source. */

#define PNG_F_HIST   32768u      /* deflate window kept behind the inflate position */
#define PNG_F_RING   16u         /* padded rows in the unfilter ring */
#define PNG_F_GROUP  8u
#define PNG_F_FRONT  16u         /* bytes before each ring row (the wavefront reads prev - 8) */
#define PNG_F_SLACK  4096u       /* readable bytes past the window end */

typedef struct timg_png_fast {
    timg_pinf_state *st;
    uint8_t  *zbuf;       /* the concatenated IDAT data when there is more than one chunk */
    uint8_t  *win;        /* PNG_F_HIST + cap + PNG_F_SLACK bytes */
    size_t    cap;
    size_t    wlen;       /* window bytes before the slack: PNG_F_HIST + cap, or the whole stream if smaller */
    uint8_t  *out;        /* inflate position in win */
    uint8_t  *row;        /* the first raw row not yet unfiltered (filter byte first) */
    uint64_t  base;       /* stream offset of win[0] */
    uint64_t  total;      /* h * stride */
    uint8_t  *ring;
    size_t    pitch;
    uint8_t  *zero;       /* the zero row above row 0 */
    uint8_t  *scratch;    /* stand-in rows for a short last group */
    uint64_t  rb;         /* bytes per row, without the filter byte */
    uint64_t  stride;     /* rb + 1 */
    uint64_t  cpu;
    uint32_t  h, w, bpp, tier;
    uint32_t  rows_unf;   /* rows unfiltered (or, when draining, checked) */
    uint32_t  rows_out;   /* rows handed over */
    uint32_t  adler;
    int       ended;      /* inflate reached the end of the final block */
    int       bad;
} timg_png_fast;

static uint8_t *png_fast_ring_row(const timg_png_fast *f, uint32_t y)
{
    return f->ring + (size_t)(y % PNG_F_RING) * f->pitch + PNG_F_FRONT;
}

static void png_fast_close(timg_png_fast *f)
{
    timg_pinf_close(f->st);
    free(f->zbuf);
    free(f->win);
    free(f->ring);
    free(f->zero);
    free(f->scratch);
    memset(f, 0, sizeof *f);
}

/* 0 ready, -1 not taken (no memory, or a size this source does not handle): use the exact source. */
static int png_fast_open(timg_png_fast *f, const uint8_t *buf, uint64_t len, uint64_t pos, uint64_t idat_rem,
                         uint32_t w, uint32_t h, uint32_t bpp, uint32_t tier, uint64_t cpu)
{
    memset(f, 0, sizeof *f);
    f->rb = (uint64_t)w * bpp;
    f->stride = f->rb + 1u;
    f->total = f->stride * h;
    /* rows over 4 MiB (a million RGBA pixels): the ring and window would hold tens of rows of them */
    if (f->stride > ((uint64_t)4u << 20) || f->total > (uint64_t)SIZE_MAX / 2u) {
        return -1;
    }

    /* the zlib stream: this IDAT's data, then each directly following IDAT / DDAT chunk, as the exact source reads
     * it (chunk CRCs unread, each chunk clipped to the file) */
    uint64_t first = idat_rem < len - pos ? idat_rem : len - pos;
    uint64_t zlen = first;
    uint32_t nchunks = 1u;
    uint64_t p = pos + idat_rem;
    while (p <= len && len - p >= 12u) {
        uint32_t clen = timg_be32(buf + p + 4u);
        uint32_t tag = timg_be32(buf + p + 8u);
        if (tag != PNG_TAG('I', 'D', 'A', 'T') && tag != PNG_TAG('D', 'D', 'A', 'T')) {
            break;
        }
        p += 12u;
        zlen += clen < len - p ? clen : len - p;
        nchunks++;
        p += clen;
    }
    const uint8_t *z = buf + pos;
    if (nchunks > 1u) {
        if (zlen > (uint64_t)SIZE_MAX) {
            return -1;
        }
        f->zbuf = (uint8_t *)malloc((size_t)zlen + 1u);
        if (f->zbuf == NULL) {
            return -1;
        }
        memcpy(f->zbuf, buf + pos, (size_t)first);
        uint64_t q = first;
        p = pos + idat_rem;
        for (uint32_t c = 1u; c < nchunks; c++) {
            uint32_t clen = timg_be32(buf + p + 4u);
            p += 12u;
            uint64_t take = clen < len - p ? clen : len - p;
            memcpy(f->zbuf + q, buf + p, (size_t)take);
            q += take;
            p += clen;
        }
        z = f->zbuf;
    }

    size_t stride = (size_t)f->stride;
    f->cap = (size_t)262144u > 10u * stride ? (size_t)262144u : 10u * stride;
    f->pitch = ((size_t)f->rb + PNG_F_FRONT + 128u + 63u) & ~(size_t)63u;
    f->st = timg_pinf_open(z, (size_t)zlen, cpu);
    /* a stream that fits whole never slides, so its window is just the stream (small images: no 300 KB to zero) */
    f->wlen = (uint64_t)(PNG_F_HIST + f->cap) > f->total ? (size_t)f->total : PNG_F_HIST + f->cap;
    f->win = (uint8_t *)calloc(1u, f->wlen + PNG_F_SLACK);
    f->ring = (uint8_t *)calloc(PNG_F_RING, f->pitch);
    f->zero = (uint8_t *)calloc(1u, f->pitch);
    f->scratch = (uint8_t *)calloc(2u, f->pitch);
    if (f->st == NULL || f->win == NULL || f->ring == NULL || f->zero == NULL || f->scratch == NULL) {
        png_fast_close(f);
        return -1;
    }
    f->out = f->win;
    f->row = f->win;
    f->h = h;
    f->w = w;
    f->bpp = bpp;
    f->tier = tier;
    f->cpu = cpu;
    f->adler = 1u;
    return 0;
}

/* Inflate until n whole raw rows are in the window from f->row on. 0 ok, -1 bad. */
static int png_fast_inflate(timg_png_fast *f, size_t need)
{
    while ((size_t)(f->out - f->row) < need) {
        if (f->ended) {
            return -1;   /* the stream ended short */
        }
        /* slide: keep the deflate window and the unconsumed rows */
        uint8_t *keep = (size_t)(f->out - f->win) > PNG_F_HIST ? f->out - PNG_F_HIST : f->win;
        if (keep > f->row) {
            keep = f->row;
        }
        size_t drop = (size_t)(keep - f->win);
        if (drop != 0u) {
            memmove(f->win, keep, (size_t)(f->out - keep));
            f->base += drop;
            f->out -= drop;
            f->row -= drop;
        }
        uint64_t left = f->total - (f->base + (uint64_t)(f->out - f->win));
        uint8_t *wend = f->win + f->wlen;
        int fin = (uint64_t)(wend - f->out) >= left;
        uint8_t *end = fin ? f->out + left : wend;
        timg_pinf_set_window(f->st, f->win, f->out, end, fin);
        int r = timg_pinf_run(f->st, fin ? end : end - 300);
        f->out = timg_pinf_out(f->st);
        if (r < 0 || (r == 0 && fin)) {
            return -1;
        }
        if (r == 1) {
            f->ended = 1;
        }
    }
    return 0;
}

/* Unfilter the next group of up to 8 rows into the ring (or, with check_only, just validate it). 0 ok, -1 bad. */
static int png_fast_group(timg_png_fast *f, int check_only)
{
    uint32_t n = f->h - f->rows_unf;
    if (n > PNG_F_GROUP) {
        n = PNG_F_GROUP;
    }
    size_t stride = (size_t)f->stride;
    if (png_fast_inflate(f, (size_t)n * stride) != 0) {
        return -1;
    }
    f->adler = timg_pinf_adler32(f->adler, f->row, (size_t)n * stride, f->cpu);
    /* Paeth and Avg rows go through the 8-row wavefront (any whole-byte pixel: 1 to 8 bytes), and only where that
     * beats row at a time */
    int heavy = 0;
    for (uint32_t k = 0u; k < n; k++) {
        uint8_t ft = f->row[(size_t)k * stride];
        if (ft > 4u) {
            return -1;
        }
        heavy |= ft == 3u || ft == 4u;
    }
    if (!check_only) {
        uint32_t y0 = f->rows_unf;
        const uint8_t *prev = y0 != 0u ? png_fast_ring_row(f, y0 - 1u) : f->zero + PNG_F_FRONT;
#if defined(TIMG_ARCH_ARM64)
        if (heavy && f->tier == TOKS_IMG_TIER_NEON) {
            const uint8_t *raw[PNG_F_GROUP];
            uint8_t *dst[PNG_F_GROUP];
            for (uint32_t k = 0u; k < n; k++) {
                raw[k] = f->row + (size_t)k * stride;
                dst[k] = png_fast_ring_row(f, y0 + k);
            }
            if (png_unfilter_w8_neon(raw, prev, dst, f->w, f->bpp, n, f->scratch + PNG_F_FRONT) != 0) {
                return -1;
            }
            heavy = -1;
        }
#elif defined(TIMG_ARCH_X86_64)
        if (heavy && f->tier == TOKS_IMG_TIER_AVX2) {
            const uint8_t *raw[PNG_F_GROUP];
            uint8_t *dst[PNG_F_GROUP];
            for (uint32_t k = 0u; k < n; k++) {
                raw[k] = f->row + (size_t)k * stride;
                dst[k] = png_fast_ring_row(f, y0 + k);
            }
            if (png_unfilter_w8_avx2(raw, prev, dst, f->w, f->bpp, n, f->scratch + PNG_F_FRONT) != 0) {
                return -1;
            }
            heavy = -1;
        }
#endif
        if (heavy >= 0) {
            for (uint32_t k = 0u; k < n; k++) {
                const uint8_t *raw = f->row + (size_t)k * stride;
                uint8_t *dst = png_fast_ring_row(f, y0 + k);
                memcpy(dst, raw + 1, (size_t)f->rb);
                if (png_unfilter(f->tier, dst, prev, (size_t)f->rb, f->bpp, raw[0]) != 0) {
                    return -1;
                }
                prev = dst;
            }
        }
    }
    f->row += (size_t)n * stride;
    f->rows_unf += n;
    if (f->rows_unf == f->h) {
        /* the whole image: the stream must end right here (a fin window always runs to the final block), with
         * its checksum */
        if (f->out != f->row || f->ended == 0 || f->adler != timg_pinf_adler_want(f->st)) {
            return -1;
        }
    }
    return 0;
}

static int64_t timg_png_fast_next_rows(void *ud, uint8_t *dst, uint32_t max_rows, uint32_t *got_rows)
{
    timg_png_fast *f = (timg_png_fast *)ud;
    if (got_rows != NULL) {
        *got_rows = 0u;
    }
    if (f == NULL || dst == NULL || got_rows == NULL || max_rows == 0u) {
        return TOKS_IMG_E_ARG;
    }
    if (f->bad || f->rows_out >= f->h) {
        f->bad = 1;
        return TOKS_IMG_E_FORMAT;
    }
    if (f->rows_out == f->rows_unf && png_fast_group(f, 0) != 0) {
        f->bad = 1;
        return TOKS_IMG_E_FORMAT;
    }
    uint32_t n = f->rows_unf - f->rows_out;
    if (n > max_rows) {
        n = max_rows;
    }
    for (uint32_t k = 0u; k < n; k++) {
        memcpy(dst + (uint64_t)k * f->rb, png_fast_ring_row(f, f->rows_out + k), (size_t)f->rb);
    }
    f->rows_out += n;
    *got_rows = n;
    return 0;
}

/* Validate the rest of the stream without handing rows over. 0 ok, -1 bad. */
static int png_fast_drain(timg_png_fast *f)
{
    while (f->rows_unf < f->h) {
        if (png_fast_group(f, 1) != 0) {
            f->bad = 1;
            return -1;
        }
    }
    return 0;
}

/* Full-frame decode through the fast source: every row unpacked into pix. 0 done, -1 use the exact loop. */
static int png_dec_fast(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len, uint64_t pos, uint64_t idat_rem,
                        const png_meta *m, uint8_t *pix)
{
    uint32_t tier = (ctx != NULL) ? ctx->tier : TOKS_IMG_TIER_SCALAR;
    uint64_t cpu = (ctx != NULL) ? ctx->cpu_features : 0u;
    timg_png_fast f;
    /* 1, 2 and 4-bit pixels: PNG filters those rows byte by byte (bpp 1), so the source sees a row of bytes */
    uint32_t fw = (m->bits_pp & 7u) != 0u ? (uint32_t)(((uint64_t)m->w * m->bits_pp + 7u) >> 3) : m->w;
    if (png_fast_open(&f, buf, len, pos, idat_rem, fw, m->h, m->fbpp, tier, cpu) != 0) {
        return -1;
    }
    int rc = 0;
    while (f.rows_unf < f.h) {
        uint32_t y0 = f.rows_unf;
        if (png_fast_group(&f, 0) != 0) {
            rc = -1;
            break;
        }
        for (uint32_t y = y0; y < f.rows_unf; y++) {
            png_unpack(m->kind, png_fast_ring_row(&f, y), pix + (uint64_t)y * m->pitch, m->w, 0u, 1u);
        }
    }
    png_fast_close(&f);
    return rc;
}

static int png_valid_ctype_depth(uint8_t ctype, uint8_t depth)
{
    switch (ctype) {
    case 0u: return depth == 1u || depth == 2u || depth == 4u || depth == 8u || depth == 16u;
    case 3u: return depth == 1u || depth == 2u || depth == 4u || depth == 8u;
    case 2u:
    case 4u:
    case 6u: return depth == 8u || depth == 16u;
    default: return 0;
    }
}

int64_t timg_png_encode_stream(const toks_img_ctx *ctx, const uint8_t *buf, uint64_t len,
                               int out_kind, void *out, uint64_t cap, toks_img_geo *geo)
{
    if (geo != NULL) {
        memset(geo, 0, sizeof *geo);
    }
    if (ctx == NULL || buf == NULL || (out == NULL && cap != 0u)) {
        return TOKS_IMG_E_ARG;
    }
    if (out_kind != TIMG_OUT_RGB8 && out_kind != TIMG_OUT_F32 && out_kind != TIMG_OUT_BF16) {
        return TOKS_IMG_E_ARG;
    }

    if (len < 8ull || memcmp(buf, k_png_sig, 8u) != 0) {
        return TOKS_IMG_E_FORMAT;
    }

    const uint8_t *ihdr = NULL;
    uint32_t img_w = 0u;
    uint32_t img_h = 0u;
    uint32_t img_lace = 0u;
    uint32_t img_ctype = 0u;
    uint32_t img_depth = 0u;

    uint64_t pos = 8ull;
    uint64_t idat_rem = 0ull;
    int have_idat = 0;

    /* Walk chunks up to the first IDAT with identical CRC/IHDR/tRNS/fcTL checks as timg_dec_png. */
    while (1) {
        if (len - pos < 8ull) {
            return TOKS_IMG_E_FORMAT;
        }
        uint32_t clen = timg_be32(buf + pos);
        uint32_t tag = timg_be32(buf + pos + 4u);

        if (tag == PNG_TAG('I', 'D', 'A', 'T')) {
            have_idat = 1;
            pos += 8ull;
            idat_rem = (uint64_t)clen;
            break;
        }

        if ((clen & 0x80000000u) != 0u || (uint64_t)clen + 12ull > len - pos) {
            return TOKS_IMG_E_FORMAT;
        }
        uint32_t got_crc = png_crc32(buf + pos + 4u, (size_t)((uint64_t)clen + 4ull));
        uint32_t exp_crc = timg_be32(buf + pos + 8u + clen);
        if (got_crc != exp_crc) {
            return TOKS_IMG_E_FORMAT;
        }

        const uint8_t *cdata = buf + pos + 8u;
        if (tag == PNG_TAG('I', 'E', 'N', 'D') || tag == PNG_TAG('f', 'd', 'A', 'T')) {
            return TOKS_IMG_E_FORMAT;
        } else if (tag == PNG_TAG('I', 'H', 'D', 'R')) {
            if (clen < 13u) {
                return TOKS_IMG_E_FORMAT;
            }
            if (ihdr != NULL) {
                if (memcmp(cdata, ihdr, 13u) != 0) {
                    return TOKS_IMG_E_FORMAT;
                }
            } else {
                uint32_t w = timg_be32(cdata);
                uint32_t h = timg_be32(cdata + 4u);
                if (w == 0u || h == 0u || (w & 0x80000000u) != 0u || (h & 0x80000000u) != 0u) {
                    return TOKS_IMG_E_FORMAT;
                }
                if ((uint64_t)w * (uint64_t)h > TOKS_IMG_MAX_PIXELS) {
                    return TOKS_IMG_E_LIMIT;
                }
                if (cdata[11] != 0u) {
                    return TOKS_IMG_E_FORMAT;
                }
                uint8_t depth = cdata[8];
                uint8_t ctype = cdata[9];
                if (!png_valid_ctype_depth(ctype, depth)) {
                    return TOKS_IMG_E_FORMAT;
                }
                ihdr = cdata;
                img_w = w;
                img_h = h;
                img_lace = (cdata[12] != 0u) ? 1u : 0u;
                img_ctype = ctype;
                img_depth = depth;
            }
        } else if (tag == PNG_TAG('t', 'R', 'N', 'S')) {
            if (ihdr != NULL) {
                if ((img_ctype == 2u && clen < 6u) ||
                    (img_ctype == 0u && clen < 2u)) {
                    return TOKS_IMG_E_FORMAT;
                }
            }
        } else if (tag == PNG_TAG('f', 'c', 'T', 'L')) {
            if (clen < 26u || ihdr == NULL) {
                return TOKS_IMG_E_FORMAT;
            }
            uint32_t fw = timg_be32(cdata + 4u);
            uint32_t fh = timg_be32(cdata + 8u);
            uint32_t fx = timg_be32(cdata + 12u);
            uint32_t fy = timg_be32(cdata + 16u);
            if (fw != img_w || fh != img_h || fx != 0u || fy != 0u) {
                return TOKS_IMG_E_UNSUPPORTED;
            }
        }

        pos += (uint64_t)clen + 12ull;
    }

    if (!have_idat || ihdr == NULL) {
        return TOKS_IMG_E_FORMAT;
    }

    /* Eligible ONLY for non-interlaced 8-bit RGB, RGBA, and LA (tRNS never alters their pixels). */
    uint32_t img_mode;
    uint32_t img_obpp;
    if (img_lace != 0u || img_depth != 8u) {
        return TIMG_STREAM_FALLBACK;
    }
    if (img_ctype == 2u) {
        img_mode = TOKS_IMG_MODE_RGB;
        img_obpp = 3u;
    } else if (img_ctype == 6u) {
        img_mode = TOKS_IMG_MODE_RGBA;
        img_obpp = 4u;
    } else if (img_ctype == 4u) {
        img_mode = TOKS_IMG_MODE_LA;
        img_obpp = 2u;
    } else {
        return TIMG_STREAM_FALLBACK;
    }
    uint32_t img_fbpp = img_obpp;

    toks_img_geo g;
    int64_t grc = toks_img_geometry(ctx, img_w, img_h, &g);
    if (grc != 0) {
        return grc;
    }
    uint64_t required = (out_kind == TIMG_OUT_RGB8) ? g.rgb_bytes : g.tensor_elems;
    if (required > (uint64_t)INT64_MAX) {
        return TOKS_IMG_E_LIMIT;
    }

    if (out != NULL && cap < required) {
        if (geo != NULL) {
            *geo = g;
        }
        return TOKS_IMG_E_CAP;
    }

    uint64_t row_bytes = (uint64_t)img_w * (uint64_t)img_obpp;
    if (row_bytes > (uint64_t)SIZE_MAX - 1ull) {
        return TOKS_IMG_E_NOMEM;
    }

    timg_stream_src s;
    memset(&s, 0, sizeof s);
    s.w = img_w;
    s.h = img_h;
    s.mode = img_mode;
    s.has_trns = 0u;
    s.trns_v = 0u;
    s.pcore = 0u;
    s.is_rgbx = 0u;
    s.pal = NULL;

    /* Fast source first; on anything it does not vouch for, start over with the exact source. */
    timg_png_fast fast;
    if (png_fast_open(&fast, buf, len, pos, idat_rem, img_w, img_h, img_fbpp, ctx->tier, ctx->cpu_features) == 0) {
        int64_t fret;
        if (out == NULL && cap == 0u) {
            fret = (png_fast_drain(&fast) == 0) ? (int64_t)required : TOKS_IMG_E_FORMAT;
        } else {
            s.next_rows = timg_png_fast_next_rows;
            s.ud = &fast;
            fret = timg_stream_encode(ctx, &s, &g, out_kind, out, cap);
            if (fret >= 0 && fast.rows_unf < img_h) {
                (void)png_fast_drain(&fast);
            }
        }
        int fast_bad = fast.bad;
        png_fast_close(&fast);
        if (!fast_bad) {
            if (fret >= 0 && geo != NULL) {
                *geo = g;
            }
            return fret;
        }
    }

    uint8_t  *curb = (uint8_t *)calloc(1u, (size_t)(row_bytes + 1ull));
    uint8_t  *prvb = (uint8_t *)calloc(1u, (size_t)(row_bytes + 1ull));
    timg_inf *inf  = (timg_inf *)malloc(sizeof(timg_inf));
    if (curb == NULL || prvb == NULL || inf == NULL) {
        free(inf);
        free(curb);
        free(prvb);
        return TOKS_IMG_E_NOMEM;
    }
    timg_inf_init(inf);

    timg_png_stream_state ps;
    memset(&ps, 0, sizeof ps);
    ps.buf = buf;
    ps.len = len;
    ps.pos = pos;
    ps.idat_rem = idat_rem;
    ps.in_ptr = NULL;
    ps.avail_in = 0u;
    ps.inf = inf;
    ps.curb = curb;
    ps.prvb = prvb;
    ps.tier = ctx->tier;
    ps.h = img_h;
    ps.fbpp = img_fbpp;
    ps.rows_read = 0u;
    ps.stream_ended = 0u;
    ps.row_bytes = row_bytes;
    ps.err = 0;

    int64_t ret;
    if (out == NULL && cap == 0u) {
        /* Sizing query: validate entire deflate + unfilter stream with zero full-frame alloc. */
        int64_t drc = timg_png_drain_rows(&ps);
        ret = (drc != 0) ? drc : (int64_t)required;
    } else {
        s.next_rows = timg_png_next_rows;
        s.ud = &ps;

        ret = timg_stream_encode(ctx, &s, &g, out_kind, out, cap);
        if (ret >= 0 && ps.rows_read < img_h) {
            int64_t drc = timg_png_drain_rows(&ps);
            if (drc != 0) {
                ret = drc;
            }
        }
    }

    free(inf);
    free(curb);
    free(prvb);

    if (ret >= 0 && geo != NULL) {
        *geo = g;
    }
    return ret;
}
