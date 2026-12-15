/* SPDX-License-Identifier: Apache-2.0 */
/* cloc.c: number and date conversions in the C locale whatever the host process set with setlocale. Python's float
 * repr, float() and json parse with '.' and print English day and month names (datetime.strftime in the C locale),
 * so a host running under de_DE must not turn 0.7 into 0 or '7,0e-01'. POSIX: a per-thread uselocale swap around
 * the libc call; win32: the _l variants. Also the one time conversion (gmtime_r / localtime_r are not win32). */
#if !defined(_WIN32)
#  define _POSIX_C_SOURCE 200809L
#endif
#include <locale.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#if defined(__APPLE__)
#  include <xlocale.h>
#endif
#include "chat.h"

#if defined(_WIN32)
static _locale_t cloc(void)
{
    static _locale_t l;                                         /* benign race: every thread creates the same C locale */
    if (!l) l = _create_locale(LC_ALL, "C");
    return l;
}
double c_strtod(const char *s, char **end) { return _strtod_l(s, end, cloc()); }
int c_snprintf(char *b, size_t n, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int k = _vsnprintf_l(b, n, fmt, cloc(), ap);
    va_end(ap);
    if (k < 0) {                                                /* msvcrt: -1 when truncated; count it as c99 does */
        va_start(ap, fmt);
        k = _vscprintf_l(fmt, cloc(), ap);
        va_end(ap);
    }
    if (n) b[(size_t)k < n ? (size_t)k : n - 1] = 0;
    return k;
}
size_t c_strftime(char *b, size_t n, const char *fmt, const struct tm *tm) { return _strftime_l(b, n, fmt, tm, cloc()); }
int c_tm(int64_t t, int utc, struct tm *out)
{
    __time64_t tt = (__time64_t)t;
    return (utc ? _gmtime64_s(out, &tt) : _localtime64_s(out, &tt)) == 0;
}
#else
#include <pthread.h>
static locale_t cl;
static pthread_once_t cl_once = PTHREAD_ONCE_INIT;
static void cl_init(void) { cl = newlocale(LC_ALL_MASK, "C", (locale_t)0); }
static locale_t enter(void)
{
    (void)pthread_once(&cl_once, cl_init);
    return cl ? uselocale(cl) : (locale_t)0;
}
static void leave(locale_t old) { if (old) (void)uselocale(old); }

double c_strtod(const char *s, char **end)
{
    locale_t old = enter();
    double d = strtod(s, end);
    leave(old);
    return d;
}
int c_snprintf(char *b, size_t n, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    locale_t old = enter();
    int k = vsnprintf(b, n, fmt, ap);
    leave(old);
    va_end(ap);
    return k;
}
size_t c_strftime(char *b, size_t n, const char *fmt, const struct tm *tm)
{
    locale_t old = enter();
    size_t k = strftime(b, n, fmt, tm);
    leave(old);
    return k;
}
int c_tm(int64_t t, int utc, struct tm *out)
{
    time_t tt = (time_t)t;
    return (utc ? gmtime_r(&tt, out) : localtime_r(&tt, out)) != NULL;
}
#endif
