/* SPDX-License-Identifier: Apache-2.0 */
/* Wheel image archive only. New glibc headers select fstat@2.33 and the linker selects dl*@2.34.
 * Use the glibc 2.17 interfaces on both wheel architectures; keep the native builds unchanged. */
#define _GNU_SOURCE 1
#include <sys/stat.h>
#ifdef __GLIBC__
#  if defined(__x86_64__)
#    define IMG_STAT_VER 1
#    define IMG_GLIBC "GLIBC_2.2.5"
#  elif defined(__aarch64__)
#    define IMG_STAT_VER 0
#    define IMG_GLIBC "GLIBC_2.17"
#  endif
#  if __GLIBC_PREREQ(2, 33)
extern int __fxstat(int, int, struct stat *);
#    define fstat(fd, st) __fxstat(IMG_STAT_VER, (fd), (st))
#  endif
#  if __GLIBC_PREREQ(2, 34)
__asm__(".symver dlopen,dlopen@" IMG_GLIBC "\n"
        ".symver dlsym,dlsym@" IMG_GLIBC "\n"
        ".symver dlclose,dlclose@" IMG_GLIBC);
#  endif
#endif
