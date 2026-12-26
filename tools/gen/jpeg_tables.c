/* SPDX-License-Identifier: Apache-2.0 */
/* Host tool. Emit C initializers using the target's table widths and the
 * same Huffman decoder construction used for custom tables at runtime. */
#include <inttypes.h>
#include <stdio.h>
#include "jpeg_common.h"
#include "jpeg_huffman.h"

static void build_dense_table(const jtable *t, dense_entry *dense, unsigned look)
{
    unsigned entries = 1u << look;
    memset(dense, 0, entries * sizeof *dense);
    for (unsigned k = 1; k <= look; k++)
        for (unsigned j = 0; j < t->count[k]; j++) {
            unsigned sym = t->symbols[t->base[k] + j], size = sym & 15u;
            unsigned start = (t->first[k] + j) << (look - k), reps = 1u << (look - k);
            for (unsigned z = 0; z < reps; z++) {
                unsigned entry = 0;
                if (size <= 10 && k + size <= look) {
                    int a = (int)((z >> (look - k - size)) & ((1u << size) - 1u));
                    if (size && a < (1 << (size - 1)))
                        a += 1 - (1 << size);
#if defined(TIMG_ARCH_X86_64)
                    /* The common loop consumes the coefficient and its preceding zeros together. */
                    unsigned advance = sym ? 1 + (sym >> 4) : 0;
                    if (size || !sym || sym == 240)
                        entry = ((k + size) << 24) | (advance << 16) | (uint16_t)a;
#else
                    entry = ((k + size) << 24) | (sym << 16) | (uint16_t)a;
#endif
                } else if (size <= 10) {
                    entry = (k << 24) | (sym << 16) | 0x8000u;
                }
                dense[start + z] = entry;
            }
        }
#if defined(TIMG_ARCH_ARM64)
    /* Record a second symbol or EOB when the bits left in the prefix
     * determine it. Each entry stores its own width. */
    for (unsigned z = 0; z < entries; z++) {
        uint32_t a = (uint32_t)dense[z];
        unsigned used = (a >> 24) & 31u, sym = (a >> 16) & 255u;
        if (!used || used >= look || !(sym & 15u) || (int16_t)a == INT16_MIN)
            continue;
        uint32_t b = (uint32_t)dense[(z << used) & (entries - 1u)];
        unsigned eb = (b >> 24) & 31u, next = (b >> 16) & 255u;
        if (eb && used + eb <= look && (int16_t)b != INT16_MIN && (next == 0 || (next & 15u))) {
            dense[z] = ((uint64_t)b << 32) | a;
        }
    }
#endif
}

#if defined(TIMG_JPEG_COMPACT_TABLES)
/* Each compact prefix spans two standard prefixes. A packet which consumes
 * the extra bit can still represent its first coefficient, if that fits. */
static void narrow_packets(uint64_t *dst, const uint64_t *full, const jtable *ac)
{
    for (unsigned i = 0; i < COMPACT_SIZE; i++) {
        uint64_t packet = full[2 * i];
        unsigned used = (unsigned)((packet >> 48) & 255u);
        unsigned eob = (unsigned)(packet >> 56);
        if (used <= COMPACT_LOOK) {
            if (used + eob > COMPACT_LOOK)
                packet &= UINT64_C(0x00ffffffffffffff);
        } else {
            uint32_t a = ac->combined[i];
            unsigned width = a >> 24, sym = (a >> 16) & 255u, run = sym >> 4;
            packet = 0;
            if (width && width <= COMPACT_LOOK && (sym & 15u))
                packet = ((uint64_t)width << 48) | ((uint64_t)run << 40) | ((uint64_t)run << 32) | (a & 4095u);
        }
        dst[i] = packet;
    }
}
#endif

static void fill_standard_tables(jpeg_codebooks *common)
{
    for (unsigned kind = 0; kind < 2; kind++) {
        for (unsigned id = 0; id < 2; id++) {
            const huff_definition *def = &standard_definitions[kind][id];
            huff_table(&common->tables[kind][id], def->data, def->size, kind, LOOK,
                       common->fast[kind][id], common->combined[kind][id]);
#if defined(TIMG_JPEG_COMPACT_TABLES)
            jtable *compact = &common->compact[kind][id];
            huff_table(compact, def->data, def->size, kind, COMPACT_LOOK,
                       common->compact_fast[kind][id], common->compact_combined[kind][id]);
#endif
            if (kind) {
                jtable *table = &common->tables[kind][id];
                build_dense_table(table, common->dense_ac[id], DENSE_BITS);
                build_dense_table(table, common->small_ac[id], SMALL_DENSE_BITS);
                table->dense = common->dense_ac[id];
                build_ac_packets(&common->tables[kind][id], common->packets[id]);
#if defined(TIMG_JPEG_COMPACT_TABLES)
                narrow_packets(common->compact_packets[id], common->packets[id], &common->compact[kind][id]);
#endif
            }
        }
    }
}

static void emit_row(const void *data, size_t count, size_t width)
{
    putchar('{');
    for (size_t i = 0; i < count; i++) {
        uint64_t value;
        switch (width) {
        case 1: value = ((const uint8_t *)data)[i]; break;
        case 2: value = ((const uint16_t *)data)[i]; break;
        case 4: value = ((const uint32_t *)data)[i]; break;
        default: value = ((const uint64_t *)data)[i]; break;
        }
        if (i % 12 == 0)
            putchar('\n');
        printf("0x%" PRIx64 ",", value);
    }
    putchar('}');
}

#define ROW(array) emit_row((array), sizeof(array) / sizeof((array)[0]), sizeof((array)[0]))

static void emit_descriptors(const jtable tables[2][2], const char *prefix, const char *field)
{
    printf(".%s = {\n", field);
    for (unsigned kind = 0; kind < 2; kind++) {
        for (unsigned id = 0; id < 2; id++) {
            const jtable *t = &tables[kind][id];
            printf("[%u][%u] = { .fast = timg_jpeg_standard.%sfast[%u][%u],\n", kind, id, prefix, kind, id);
            printf(".combined = timg_jpeg_standard.%scombined[%u][%u],\n", prefix, kind, id);
            if (t->dense)
                printf(".dense = timg_jpeg_standard.dense_ac[%u],\n", id);
            printf(".look = %u, .present = %u, .zero_width = %u, .zero_code = %u,\n",
                   t->look, t->present, t->zero_width, t->zero_code);
            printf(".first = "); ROW(t->first);
            printf(", .base = "); ROW(t->base);
            printf(", .count = "); ROW(t->count);
            printf(", .symbols = "); ROW(t->symbols);
            puts("},");
        }
    }
    puts("},");
}

/* One row per component class (luma, chroma), with a separate DC/AC
 * dimension for fields used by both kinds of Huffman codes. */
static void emit_field(const char *name, const void *data, size_t kinds, size_t count, size_t width)
{
    const unsigned char *row = data;
    printf(".%s = {\n", name);
    for (size_t kind = 0; kind < kinds; kind++) {
        for (size_t id = 0; id < 2; id++) {
            if (kinds > 1)
                printf("[%zu]", kind);
            printf("[%zu] = ", id);
            emit_row(row, count, width);
            puts(",");
            row += count * width;
        }
    }
    puts("},");
}

#define LENGTH(a) (sizeof(a) / sizeof((a)[0]))
#define FIELD2(f) emit_field(#f, &common.f, 1, LENGTH(common.f[0]), sizeof(common.f[0][0]))
#define FIELD3(f) emit_field(#f, &common.f, 2, LENGTH(common.f[0][0]), sizeof(common.f[0][0][0]))

int main(void)
{
    static jpeg_codebooks common;
    fill_standard_tables(&common);
    puts("/* Generated by tools/gen/jpeg_tables.c. */");
    puts("const jpeg_codebooks timg_jpeg_standard = {");
    emit_descriptors(common.tables, "", "tables");
    FIELD3(fast);
    FIELD3(combined);
    FIELD2(packets);
    FIELD2(dense_ac);
    FIELD2(small_ac);
#if defined(TIMG_JPEG_COMPACT_TABLES)
    emit_descriptors(common.compact, "compact_", "compact");
    FIELD3(compact_fast);
    FIELD3(compact_combined);
    FIELD2(compact_packets);
#endif
    puts("};");
    return fflush(stdout) || ferror(stdout);
}
