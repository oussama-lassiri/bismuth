/* Keep length-bearing Fortran callers separate from the C translators' ABI. */
#include <stdint.h>
#include <string.h>

#ifdef BISMUTH_ILP64
typedef int64_t blasint;
#else
typedef int32_t blasint;
#endif

extern blasint lsame_(const char *a, const char *b);
extern int xerbla_(const char *name, const blasint *info, blasint len);

blasint bismuth_f2c_lsamen_(const blasint *n, const char *a, const char *b) {
    for (blasint i = 0; i < *n; ++i) {
        if (!lsame_(a + i, b + i)) {
            return 0;
        }
    }
    return 1;
}

blasint lsamen_(const blasint *n, const char *a, const char *b, size_t alen, size_t blen) {
    if (*n > 0 && ((size_t)*n > alen || (size_t)*n > blen)) {
        return 0;
    }
    return bismuth_f2c_lsamen_(n, a, b);
}

void xerbla_array_(const char *name, const blasint *len, const blasint *info, size_t elem_len) {
    char padded[32];
    memset(padded, ' ', sizeof padded);
    if (*len > 0 && elem_len == 1) {
        size_t count = (size_t)*len < sizeof padded ? (size_t)*len : sizeof padded;
        memcpy(padded, name, count);
    }
    xerbla_(padded, info, sizeof padded);
}

#define ENV_ARGS const blasint *ispec, const char *name, const char *opts, \
                 const blasint *n1, const blasint *n2, const blasint *n3, const blasint *n4
#define ENV_PASS ispec, padded, option, n1, n2, n3, n4

/* Translated routines use fixed-size strncpy even when NAME is not NUL terminated. */
static void pad_name(char padded[17], const char *name, size_t size) {
    size_t count = size < 16 ? size : 16;
    memset(padded, ' ', 16);
    memcpy(padded, name, count);
    padded[16] = '\0';
}

extern blasint bismuth_f2c_ilaenv_(ENV_ARGS, int name_len, int opts_len);

blasint ilaenv_(ENV_ARGS, size_t name_len, size_t opts_len) {
    char padded[17];
    char option[] = {opts_len ? opts[0] : ' ', '\0'};
    pad_name(padded, name, name_len);
    return bismuth_f2c_ilaenv_(ENV_PASS, 16, 1);
}

#define ENV_WRAPPER(routine) \
    extern blasint bismuth_f2c_##routine##_(ENV_ARGS); \
    blasint routine##_(ENV_ARGS, size_t name_len, size_t opts_len) { \
        char padded[17]; \
        char option[] = {opts_len ? opts[0] : ' ', '\0'}; \
        pad_name(padded, name, name_len); \
        return bismuth_f2c_##routine##_(ENV_PASS); \
    }

ENV_WRAPPER(ilaenv2stage)
ENV_WRAPPER(iparam2stage)
ENV_WRAPPER(iparmq)
