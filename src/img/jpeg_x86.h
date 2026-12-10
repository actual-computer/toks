/* SPDX-License-Identifier: Apache-2.0 */
/* x86 JPEG kernels. The including translation unit sets the ISA target.
 * Transform eight independent columns in parallel and transpose between passes.
 * All intermediate lanes follow the same signed fixed-point rounding as ISLOW. */
typedef int jpeg_i32x8 __attribute__((vector_size(32)));
#if !defined(TIMG_JPEG_AVX2_ONLY)
static inline __attribute__((always_inline)) void transform(jpeg_i32x8 *v, unsigned low, unsigned shift)
{
    jpeg_i32x8 a = v[0], b = v[1], c = v[2], d = v[3];
    jpeg_i32x8 e = low ? (jpeg_i32x8){0} : v[4], f = low ? (jpeg_i32x8){0} : v[5], g = low ? (jpeg_i32x8){0} : v[6],
               h = low ? (jpeg_i32x8){0} : v[7];
    jpeg_i32x8 p = (a + e) * 8192, q = (a - e) * 8192, u = c * 10703 + g * 4433, z = c * 4433 - g * 10704;
    jpeg_i32x8 ev[4] = {p + u, q + z, q - z, p - u};
    jpeg_i32x8 odd[4] = {b * 11363 + d * 9633 + f * 6437 + h * 2260, b * 9633 - d * 2259 - f * 11362 - h * 6436,
                         b * 6437 - d * 11362 + f * 2261 + h * 9633, b * 2260 - d * 6436 + f * 9633 - h * 11363};
    for (unsigned j = 0; j < 4; j++) {
        v[j] = (ev[j] + odd[j] + (1 << (shift - 1))) >> shift;
        v[7 - j] = (ev[j] - odd[j] + (1 << (shift - 1))) >> shift;
    }
}
static inline void transpose32(jpeg_i32x8 *v)
{
    __m256i p[8], q[8];
    for (unsigned i = 0; i < 4; i++) {
        p[2 * i] = _mm256_unpacklo_epi32((__m256i)v[2 * i], (__m256i)v[2 * i + 1]);
        p[2 * i + 1] = _mm256_unpackhi_epi32((__m256i)v[2 * i], (__m256i)v[2 * i + 1]);
    }
    for (unsigned i = 0; i < 2; i++)
        for (unsigned j = 0; j < 2; j++) {
            q[4 * i + j * 2] = _mm256_unpacklo_epi64(p[4 * i + j], p[4 * i + j + 2]);
            q[4 * i + j * 2 + 1] = _mm256_unpackhi_epi64(p[4 * i + j], p[4 * i + j + 2]);
        }
    for (unsigned i = 0; i < 4; i++) {
        v[i] = (jpeg_i32x8)_mm256_permute2x128_si256(q[i], q[i + 4], 0x20);
        v[i + 4] = (jpeg_i32x8)_mm256_permute2x128_si256(q[i], q[i + 4], 0x31);
    }
}
#endif
static inline __m128i sample_bytes(__m256i samples)
{
#if defined(TIMG_JPEG_AVX2_ONLY)
    __m128i half = _mm_packs_epi32(_mm256_castsi256_si128(samples), _mm256_extracti128_si256(samples, 1));
    return _mm_packus_epi16(half, half);
#else
    return _mm256_cvtusepi32_epi8(samples);
#endif
}

#if defined(TIMG_JPEG_AVX2_ONLY)
/* Pair two frequencies so each multiply-add evaluates both weights in one instruction. */
static inline __m256i pair_words(__m128i a, __m128i b)
{
    return _mm256_set_m128i(_mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(a, b));
}
static inline __m256i dot_words(__m256i x, int a, int b)
{
    return _mm256_madd_epi16(x, _mm256_set1_epi32((int)((uint16_t)a | ((uint32_t)(uint16_t)b << 16))));
}
static inline void transpose_words(__m128i a[8])
{
    __m128i b[8], c[8];
    for (unsigned i = 0; i < 4; i++) {
        b[2 * i] = _mm_unpacklo_epi16(a[2 * i], a[2 * i + 1]);
        b[2 * i + 1] = _mm_unpackhi_epi16(a[2 * i], a[2 * i + 1]);
    }
    for (unsigned i = 0; i < 2; i++)
        for (unsigned j = 0; j < 2; j++) {
            c[i * 4 + j * 2] = _mm_unpacklo_epi32(b[i * 4 + j], b[i * 4 + j + 2]);
            c[i * 4 + j * 2 + 1] = _mm_unpackhi_epi32(b[i * 4 + j], b[i * 4 + j + 2]);
        }
    for (unsigned i = 0; i < 4; i++) {
        a[i * 2] = _mm_unpacklo_epi64(c[i], c[i + 4]);
        a[i * 2 + 1] = _mm_unpackhi_epi64(c[i], c[i + 4]);
    }
}
static inline __attribute__((always_inline)) void axis_words(__m128i v[8], int low, int shift)
{
    static const short first[4] = {11363, 9633, 6437, 2260}, third[4] = {9633, -2259, -11362, -6436};
    static const short fifth[4] = {6437, -11362, 2261, 9633}, seventh[4] = {2260, -6436, 9633, -11363};
    static const short second[4] = {10703, 4433, -4433, -10703}, fourth[4] = {8192, -8192, -8192, 8192},
                       sixth[4] = {4433, -10704, 10704, -4433};
    __m256i p = pair_words(v[0], v[2]), q = pair_words(v[1], v[3]);
    __m256i r = pair_words(v[4], v[6]), t = pair_words(v[5], v[7]);
    for (unsigned i = 0; i < 4; i++) {
        __m256i even = _mm256_add_epi32(dot_words(p, 8192, second[i]), _mm256_set1_epi32(1 << (shift - 1)));
        __m256i odd = dot_words(q, first[i], third[i]);
        if (!low) {
            even = _mm256_add_epi32(even, dot_words(r, fourth[i], sixth[i]));
            odd = _mm256_add_epi32(odd, dot_words(t, fifth[i], seventh[i]));
        }
        __m256i hi = _mm256_srai_epi32(_mm256_add_epi32(even, odd), shift);
        __m256i lo = _mm256_srai_epi32(_mm256_sub_epi32(even, odd), shift);
        v[i] = _mm_packs_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
        v[7 - i] = _mm_packs_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    }
}
/* The absolute sum bound of 5600 keeps the first pass within 16 bits. */
static inline int idct(const int16_t *v, uint8_t *dst, size_t pitch, unsigned maxrow, unsigned horizontal, unsigned sum)
{
    __m128i r[8], peak = _mm_setzero_si128();
    for (unsigned i = 0; i < 8; i++)
        r[i] = _mm_loadu_si128((const void *)(v + 8 * i));
    axis_words(r, maxrow < 4, 11);
    transpose_words(r);
    axis_words(r, horizontal < 16, 18);
    if (sum > 1400) {
        for (unsigned i = 0; i < 8; i++)
            peak = _mm_max_epi16(peak, _mm_abs_epi16(r[i]));
        if (_mm_movemask_epi8(_mm_cmpgt_epi16(peak, _mm_set1_epi16(380))))
            return 0;
    }
    /* Narrow column pairs before the byte transpose. Flipping the sign bit
     * after signed saturation is equivalent to clamping the level-shifted sample. */
    __m128i c04 = _mm_packs_epi16(r[0], r[4]), c15 = _mm_packs_epi16(r[1], r[5]);
    __m128i c26 = _mm_packs_epi16(r[2], r[6]), c37 = _mm_packs_epi16(r[3], r[7]);
    __m128i c01 = _mm_unpacklo_epi8(c04, c15), c45 = _mm_unpackhi_epi8(c04, c15);
    __m128i c23 = _mm_unpacklo_epi8(c26, c37), c67 = _mm_unpackhi_epi8(c26, c37);
    __m128i left0 = _mm_unpacklo_epi16(c01, c23), right0 = _mm_unpacklo_epi16(c45, c67);
    __m128i left4 = _mm_unpackhi_epi16(c01, c23), right4 = _mm_unpackhi_epi16(c45, c67);
    __m128i rows[4] = {_mm_unpacklo_epi32(left0, right0), _mm_unpackhi_epi32(left0, right0),
                       _mm_unpacklo_epi32(left4, right4), _mm_unpackhi_epi32(left4, right4)};
    for (unsigned i = 0; i < 4; i++) {
        __m128i bytes = _mm_xor_si128(rows[i], _mm_set1_epi8((char)0x80));
        _mm_storel_epi64((void *)(dst + (2 * i) * pitch), bytes);
        _mm_storeh_pd((double *)(void *)(dst + (2 * i + 1) * pitch), _mm_castsi128_pd(bytes));
    }
    return 1;
}

#else
static inline __attribute__((always_inline)) int idct(const int16_t *v, uint8_t *dst, size_t pitch, unsigned maxrow,
                                                      unsigned horizontal, unsigned sum)
{
    jpeg_i32x8 r[8];
    for (unsigned i = 0; i < 8; i++)
        r[i] = (jpeg_i32x8)_mm256_cvtepi16_epi32(_mm_loadu_si128((const void *)(v + 8 * i)));
    if (maxrow < 4)
        transform(r, 1, 11);
    else
        transform(r, 0, 11);
    transpose32(r);
    if (horizontal < 16)
        transform(r, 1, 18);
    else
        transform(r, 0, 18);
    transpose32(r);
    if (sum > 1400u) {
        __m256i m = _mm256_setzero_si256();
        for (unsigned i = 0; i < 8; i++)
            m = _mm256_max_epi32(m, _mm256_abs_epi32((__m256i)r[i]));
        if (_mm256_movemask_epi8(_mm256_cmpgt_epi32(m, _mm256_set1_epi32(380))))
            return 0;
    }
    for (unsigned i = 0; i < 8; i++) {
        __m256i t = _mm256_max_epi32((__m256i)(r[i] + 128), _mm256_setzero_si256());
        _mm_storel_epi64((void *)(dst + i * pitch), sample_bytes(t));
    }
    return 1;
}

#endif
static const jpeg_i32x8 first_frequency = {11363, 9633, 6437, 2260, -2260, -6437, -9633, -11363};

static inline void store_samples(uint8_t *dst, jpeg_i32x8 samples)
{
    __m256i positive = _mm256_max_epi32((__m256i)samples, _mm256_setzero_si256());
    _mm_storel_epi64((void *)dst, sample_bytes(positive));
}

static void idct2(const int16_t *v, uint8_t *dst, size_t pitch)
{
    jpeg_i32x8 dc = (first_frequency * v[8] + v[0] * 8192 + 1024) >> 11;
    jpeg_i32x8 ac = (first_frequency * v[9] + v[1] * 8192 + 1024) >> 11;
    for (unsigned y = 0; y < 8; y++)
        store_samples(dst + y * pitch, ((first_frequency * ac[y] + dc[y] * 8192 + 131072) >> 18) + 128);
}

static void idct_axes(int dc, int horizontal, int vertical, uint8_t *dst, size_t pitch)
{
    jpeg_i32x8 rows = (first_frequency * vertical + (dc + 1024) * 8192 + 1024) >> 11;
    jpeg_i32x8 col = (first_frequency * horizontal + 32768) >> 11;
    for (unsigned y = 0; y < 8; y++)
        store_samples(dst + y * pitch, (col + rows[y]) >> 5);
}

#if defined(TIMG_JPEG_AVX2_ONLY)
static void idct_low_cross(const int16_t *v, uint8_t *dst, size_t pitch)
{
    const jpeg_i32x8 second = {10703, 4433, -4433, -10703, -10703, -4433, 4433, 10703};
    const jpeg_i32x8 third = {9633, -2259, -11362, -6436, 6436, 11362, 2259, -9633};
    jpeg_i32x8 rows = ((v[0] + 1024) * 8192 + first_frequency * v[8] + second * v[16] + third * v[24] + 1024) >> 11;
    jpeg_i32x8 base = second * v[2] + third * v[3] + 32768;
    if (!v[9]) {
        jpeg_i32x8 col = (base + first_frequency * v[1]) >> 11;
        for (unsigned y = 0; y < 8; y++)
            store_samples(dst + y * pitch, (rows[y] + col) >> 5);
    } else {
        jpeg_i32x8 slope = (v[1] * 8192 + first_frequency * v[9] + 1024) >> 11;
        for (unsigned y = 0; y < 8; y++)
            store_samples(dst + y * pitch, (rows[y] * 8192 + first_frequency * slope[y] + base * 4) >> 18);
    }
}
#endif

/* Sixteen pixels per conversion. The green channel has a single rounding
 * after the signed Cb and Cr products. The fourth plane supplies opaque X. */
#if defined(TIMG_JPEG_AVX2_ONLY)
typedef struct {
    __m128i r, g, b;
} jpeg_color16;
static inline __m128i pack_color(__m256i v)
{
    return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}
#else
typedef __m512i jpeg_color16;
#endif
static inline jpeg_color16 color_sixteen(__m128i y8, __m128i cb8, __m128i cr8)
{
    __m256i y = _mm256_cvtepu8_epi16(y8), bias = _mm256_set1_epi16(128);
    __m256i cb = _mm256_sub_epi16(_mm256_cvtepu8_epi16(cb8), bias),
            cr = _mm256_sub_epi16(_mm256_cvtepu8_epi16(cr8), bias);
    __m256i r = _mm256_add_epi16(_mm256_add_epi16(y, cr), _mm256_mulhrs_epi16(cr, _mm256_set1_epi16(13173)));
    __m256i b = _mm256_add_epi16(_mm256_add_epi16(y, _mm256_add_epi16(cb, cb)),
                                 _mm256_mulhrs_epi16(cb, _mm256_set1_epi16(-7471)));
    __m256i coeff = _mm256_set1_epi32((18734u << 16) | (uint16_t)-22554), round = _mm256_set1_epi32(32768);
    __m256i gl =
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(cb, cr), coeff), round), 16);
    __m256i gh =
        _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(cb, cr), coeff), round), 16);
    __m256i g = _mm256_add_epi16(_mm256_sub_epi16(y, cr), _mm256_packs_epi32(gl, gh));
#if defined(TIMG_JPEG_AVX2_ONLY)
    return (jpeg_color16){pack_color(r), pack_color(g), pack_color(b)};
#else
    __m512i planes = _mm512_castsi128_si512(_mm256_cvtusepi16_epi8(_mm256_max_epi16(r, _mm256_setzero_si256())));
    planes = _mm512_inserti32x4(planes, _mm256_cvtusepi16_epi8(_mm256_max_epi16(g, _mm256_setzero_si256())), 1);
    planes = _mm512_inserti32x4(planes, _mm256_cvtusepi16_epi8(_mm256_max_epi16(b, _mm256_setzero_si256())), 2);
    return _mm512_inserti32x4(planes, _mm_set1_epi8(-1), 3);
#endif
}
static inline __m256i vpair(const uint8_t *p, const uint8_t *q)
{
    __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const void *)p));
    return _mm256_add_epi16(_mm256_add_epi16(a, _mm256_slli_epi16(a, 1)),
                            _mm256_cvtepu8_epi16(_mm_loadu_si128((const void *)q)));
}
/* Clamp the neighbor at each image edge. Starting on pixel zero keeps
 * packed output aligned and avoids a scalar tail on common frame widths. */
static inline __m256i chroma32(const uint8_t *p, const uint8_t *q, int first, int last)
{
#if defined(TIMG_JPEG_AVX2_ONLY)
    __m256i mid = vpair(p, q);
    __m128i lo = _mm256_castsi256_si128(mid), hi = _mm256_extracti128_si256(mid, 1);
    __m256i left = first ? _mm256_set_m128i(_mm_alignr_epi8(hi, lo, 14), _mm_slli_si128(lo, 2)) : vpair(p - 1, q - 1);
    if (first)
        left = _mm256_insert_epi16(left, _mm_extract_epi16(lo, 0), 0);
    __m256i right = last ? _mm256_set_m128i(_mm_srli_si128(hi, 2), _mm_alignr_epi8(hi, lo, 2)) : vpair(p + 1, q + 1);
    if (last)
        right = _mm256_insert_epi16(right, _mm_extract_epi16(hi, 7), 15);
#else
    const __m256i prev_index = _mm256_setr_epi16(0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
    const __m256i next_index = _mm256_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15);
    __m256i mid = vpair(p, q);
    __m256i left = first ? _mm256_permutexvar_epi16(prev_index, mid) : vpair(p - 1, q - 1);
    __m256i right = last ? _mm256_permutexvar_epi16(next_index, mid) : vpair(p + 1, q + 1);
#endif
    __m256i center = _mm256_add_epi16(mid, _mm256_slli_epi16(mid, 1));
    __m256i even = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(center, left), _mm256_set1_epi16(8)), 4);
    __m256i odd = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(center, right), _mm256_set1_epi16(7)), 4);
    return _mm256_or_si256(even, _mm256_slli_epi16(odd, 8));
}

static inline void store_sixteen(uint8_t *dst, jpeg_color16 planes, unsigned bpp)
{
#if defined(TIMG_JPEG_AVX2_ONLY)
    __m128i alpha = _mm_set1_epi8(-1);
    __m128i rg0 = _mm_unpacklo_epi8(planes.r, planes.g), rg1 = _mm_unpackhi_epi8(planes.r, planes.g);
    __m128i ba0 = _mm_unpacklo_epi8(planes.b, alpha), ba1 = _mm_unpackhi_epi8(planes.b, alpha);
    __m128i a = _mm_unpacklo_epi16(rg0, ba0), b = _mm_unpackhi_epi16(rg0, ba0);
    __m128i c = _mm_unpacklo_epi16(rg1, ba1), d = _mm_unpackhi_epi16(rg1, ba1);
    if (bpp == 4) {
        _mm256_storeu_si256((__m256i *)dst, _mm256_set_m128i(b, a));
        _mm256_storeu_si256((__m256i *)(dst + 32), _mm256_set_m128i(d, c));
        return;
    }
    __m128i compact = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    a = _mm_shuffle_epi8(a, compact);
    b = _mm_shuffle_epi8(b, compact);
    c = _mm_shuffle_epi8(c, compact);
    d = _mm_shuffle_epi8(d, compact);
    _mm_storeu_si128((__m128i *)dst, _mm_or_si128(a, _mm_slli_si128(b, 12)));
    _mm_storeu_si128((__m128i *)(dst + 16), _mm_or_si128(_mm_srli_si128(b, 4), _mm_slli_si128(c, 8)));
    _mm_storeu_si128((__m128i *)(dst + 32), _mm_or_si128(_mm_srli_si128(c, 8), _mm_slli_si128(d, 4)));
#else
    /* Index each byte by its plane (multiples of 16) and pixel position. */
    static const uint8_t rgb[64] = {0,  16, 32, 1,  17, 33, 2,  18, 34, 3,  19, 35, 4,  20, 36, 5,
                                    21, 37, 6,  22, 38, 7,  23, 39, 8,  24, 40, 9,  25, 41, 10, 26,
                                    42, 11, 27, 43, 12, 28, 44, 13, 29, 45, 14, 30, 46, 15, 31, 47};
    static const uint8_t rgbx[64] = {0,  16, 32, 48, 1,  17, 33, 49, 2,  18, 34, 50, 3,  19, 35, 51,
                                     4,  20, 36, 52, 5,  21, 37, 53, 6,  22, 38, 54, 7,  23, 39, 55,
                                     8,  24, 40, 56, 9,  25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59,
                                     12, 28, 44, 60, 13, 29, 45, 61, 14, 30, 46, 62, 15, 31, 47, 63};
    __m512i index = _mm512_loadu_si512(bpp == 4 ? rgbx : rgb);
    __m512i pixels = _mm512_permutexvar_epi8(index, planes);
    if (bpp == 4)
        _mm512_storeu_si512(dst, pixels);
    else
        _mm512_mask_storeu_epi8(dst, UINT64_C(0xffffffffffff), pixels);
#endif
}
