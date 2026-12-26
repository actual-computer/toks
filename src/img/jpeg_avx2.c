/* SPDX-License-Identifier: Apache-2.0 */
/* Build the same streaming decoder for machines with AVX2. The dispatcher
 * selects a complete implementation before any ISA-specific code runs. */
#include "img.h"
#if defined(TIMG_ARCH_X86_64) && defined(TIMG_JPEG_NATIVE)
#define TIMG_JPEG_AVX2_ONLY 1
#include "jpeg_stream_impl.h"
#endif
