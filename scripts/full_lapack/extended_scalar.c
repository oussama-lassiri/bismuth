/* Supplemental routines using the SysV x86-64 x87 ABI. */
#include <complex.h>
#include <float.h>
#include <math.h>

#if !defined(__x86_64__) || !defined(__linux__) || defined(__ILP32__)
#error "Extended BLAS requires the SysV x86-64 Linux ABI"
#endif
_Static_assert(LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384 &&
               sizeof(long double) == 16 && sizeof(long double complex) == 32,
               "Extended BLAS requires x87 long double");

float scabs1_(const float complex *z) {
    return fabsf(crealf(*z)) + fabsf(cimagf(*z));
}

double dcabs1_(const double complex *z) {
    return fabs(creal(*z)) + fabs(cimag(*z));
}

long double qcabs1_(const long double complex *z) {
    return fabsl(creall(*z)) + fabsl(cimagl(*z));
}

long double qlamc3_(const long double *a, const long double *b) {
    return *a + *b;
}

long double qlamch_(const char *what) {
    /* Report the actual format limits, not OpenBLAS's historical x87 table. */
    switch (*what) {
    case 'S': case 's': case 'U': case 'u': return LDBL_MIN;
    case 'B': case 'b': return FLT_RADIX;
    case 'P': case 'p': return LDBL_EPSILON;
    case 'N': case 'n': return LDBL_MANT_DIG;
    case 'R': case 'r': return 1;
    case 'M': case 'm': return LDBL_MIN_EXP;
    case 'L': case 'l': return LDBL_MAX_EXP;
    case 'O': case 'o': return LDBL_MAX;
    default: return LDBL_EPSILON / FLT_RADIX;
    }
}

void qrotg_(long double *a, long double *b, long double *c, long double *s) {
    long double aa = fabsl(*a), bb = fabsl(*b);
    if (bb == 0) {
        *c = 1;
        *s = 0;
        *b = 0;
    } else if (aa == 0) {
        *c = 0;
        *s = 1;
        *a = *b;
        *b = 1;
    } else {
        long double scale = fmaxl(aa, bb);
        long double x = *a / scale, y = *b / scale;
        long double r = copysignl(hypotl(x, y), aa > bb ? *a : *b);
        *c = x / r;
        *s = y / r;
        *a = scale * r;
        *b = aa > bb ? *s : (*c != 0 ? 1 / *c : 1);
    }
}

void xrotg_(long double complex *a, const long double complex *b,
            long double *c, long double complex *s) {
    long double ar = creall(*a), ai = cimagl(*a);
    long double br = creall(*b), bi = cimagl(*b);
    long double ascale = fmaxl(fabsl(ar), fabsl(ai));
    long double bscale = fmaxl(fabsl(br), fabsl(bi));
    if (bscale == 0) {
        *c = 1;
        *s = 0;
        return;
    }
    long double br_scaled = br / bscale, bi_scaled = bi / bscale;
    long double bnorm = hypotl(br_scaled, bi_scaled);
    if (ascale == 0) {
        *c = 0;
        *s = CMPLXL(br_scaled / bnorm, -bi_scaled / bnorm);
        *a = bscale * bnorm;
        return;
    }
    long double ar_scaled = ar / ascale, ai_scaled = ai / ascale;
    long double anorm = hypotl(ar_scaled, ai_scaled);
    long double scale = fmaxl(ascale, bscale);
    long double an = (ascale / scale) * anorm;
    long double bn = (bscale / scale) * bnorm;
    long double norm = hypotl(an, bn);
    long double complex phase = CMPLXL(ar_scaled / anorm, ai_scaled / anorm);
    long double complex bphase = CMPLXL(br_scaled / bnorm, -bi_scaled / bnorm);
    *c = an / norm;
    *s = (bn / norm) * (phase * bphase);
    *a = CMPLXL(scale * (creall(phase) * norm), scale * (cimagl(phase) * norm));
}
