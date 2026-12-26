/* rationale: docs/notes/c-core.md §cpu.c.1 */
#include "cpu_detect.h"

uint64_t toks_cpu_features(void)
{
    return toks_detect_cpu(UINT64_MAX);
}
