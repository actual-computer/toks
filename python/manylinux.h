/* SPDX-License-Identifier: Apache-2.0 */
/* The wheel's archives only. New glibc headers select fstat@2.33, and the linker selects dl* and the pool's pthread_*
 * at the versions glibc gave them when it merged libdl and libpthread into libc (2.32 .. 2.34). Use the glibc 2.17
 * interfaces on both wheel architectures; keep the native builds unchanged. */
#ifndef __ASSEMBLER__                       /* the kernels' .S get it too */
#define _GNU_SOURCE 1
#include <sys/stat.h>
#ifdef __GLIBC__
#  if defined(__x86_64__)
#    define IMG_STAT_VER 1
#    define IMG_GLIBC "GLIBC_2.2.5"
#    define PAR_GLIBC "GLIBC_2.3.4"        /* pthread_attr_setaffinity_np's */
#  elif defined(__aarch64__)
#    define IMG_STAT_VER 0
#    define IMG_GLIBC "GLIBC_2.17"
#    define PAR_GLIBC "GLIBC_2.17"
#  endif
#  if __GLIBC_PREREQ(2, 33)
extern int __fxstat(int, int, struct stat *);
#    define fstat(fd, st) __fxstat(IMG_STAT_VER, (fd), (st))
#  endif
#  if __GLIBC_PREREQ(2, 32)
__asm__(".symver pthread_sigmask,pthread_sigmask@" IMG_GLIBC "\n"
        ".symver pthread_attr_setaffinity_np,pthread_attr_setaffinity_np@" PAR_GLIBC);
#  endif
#  if __GLIBC_PREREQ(2, 34)
__asm__(".symver dlopen,dlopen@" IMG_GLIBC "\n"
        ".symver dlsym,dlsym@" IMG_GLIBC "\n"
        ".symver dlclose,dlclose@" IMG_GLIBC "\n"
        ".symver pthread_create,pthread_create@" IMG_GLIBC "\n"
        ".symver pthread_join,pthread_join@" IMG_GLIBC);
#  endif
#endif
#endif
