/* Extended BLAS vectors not taken from the fixed-form reference. */
#include <complex.h>
#include <math.h>
#include <stdint.h>

#ifdef BISMUTH_ILP64
typedef int64_t blasint;
#else
typedef int32_t blasint;
#endif

typedef long double qreal;
typedef long double complex xcomplex;

static qreal abs1(xcomplex x) {
    return fabsl(creall(x)) + fabsl(cimagl(x));
}

#define VALUE_EXTREMUM(NAME, TYPE, RESULT, MEASURE, CMP)                       \
    RESULT NAME(                                                               \
        const blasint *n, const TYPE *x, const blasint *inc) {                 \
        if (*n <= 0 || *inc < 0) return 0;                                     \
        RESULT best = MEASURE(x[0]);                                           \
        for (int64_t i = 1; i < *n && *inc != 0; ++i) {                        \
            RESULT value = MEASURE(x[i * *inc]);                               \
            if (value CMP best) best = value;                                  \
        }                                                                      \
        return best;                                                           \
    }

#define IDENTITY(X) (X)
VALUE_EXTREMUM(smax_, float, float, IDENTITY, >)
VALUE_EXTREMUM(smin_, float, float, IDENTITY, <)
VALUE_EXTREMUM(dmax_, double, double, IDENTITY, >)
VALUE_EXTREMUM(dmin_, double, double, IDENTITY, <)
VALUE_EXTREMUM(qmax_, qreal, qreal, IDENTITY, >)
VALUE_EXTREMUM(qmin_, qreal, qreal, IDENTITY, <)
VALUE_EXTREMUM(qamax_, qreal, qreal, fabsl, >)
VALUE_EXTREMUM(qamin_, qreal, qreal, fabsl, <)
VALUE_EXTREMUM(qxamax_, xcomplex, qreal, abs1, >)
VALUE_EXTREMUM(qxamin_, xcomplex, qreal, abs1, <)

#define INDEX_EXTREMUM(NAME, TYPE, MEASURE, CMP)                               \
    blasint NAME(const blasint *n, const TYPE *x, const blasint *inc) {        \
        if (*n <= 0 || *inc <= 0) return 0;                                    \
        qreal best = MEASURE(x[0]);                                            \
        blasint index = 1;                                                     \
        for (int64_t i = 1; i < *n; ++i) {                                     \
            qreal value = MEASURE(x[i * *inc]);                                \
            if (value CMP best) {                                              \
                best = value;                                                  \
                index = i + 1;                                                 \
            }                                                                  \
        }                                                                      \
        return index;                                                          \
    }

INDEX_EXTREMUM(iqmax_, qreal, IDENTITY, >)
INDEX_EXTREMUM(iqmin_, qreal, IDENTITY, <)
INDEX_EXTREMUM(iqamax_, qreal, fabsl, >)
INDEX_EXTREMUM(iqamin_, qreal, fabsl, <)
INDEX_EXTREMUM(ixamax_, xcomplex, abs1, >)
INDEX_EXTREMUM(ixamin_, xcomplex, abs1, <)

#define SUM(NAME, TYPE, EXPR)                                                  \
    qreal NAME(const blasint *n, const TYPE *x, const blasint *inc) {          \
        qreal total = 0;                                                       \
        for (int64_t i = 0; i < *n && *inc > 0; ++i) {                         \
            TYPE value = x[i * *inc];                                          \
            total += (EXPR);                                                   \
        }                                                                      \
        return total;                                                          \
    }

SUM(qsum_, qreal, value)
SUM(qasum_, qreal, fabsl(value))
SUM(qxsum_, xcomplex, creall(value) + cimagl(value))
SUM(qxasum_, xcomplex, abs1(value))

qreal qnrm2_(const blasint *n, const qreal *x, const blasint *inc) {
    if (*n <= 0) return 0;
    if (*n == 1) return fabsl(x[0]);
    if (*inc == 0) return sqrtl(*n) * fabsl(x[0]);
    int64_t stride = *inc < 0 ? -(int64_t)*inc : *inc;
    qreal norm = 0;
    for (int64_t i = 0; i < *n; ++i) norm = hypotl(norm, x[i * stride]);
    return norm;
}

qreal qxnrm2_(const blasint *n, const xcomplex *x, const blasint *inc) {
    if (*n <= 0) return 0;
    if (*n == 1) return cabsl(x[0]);
    if (*inc == 0) return sqrtl(*n) * cabsl(x[0]);
    int64_t stride = *inc < 0 ? -(int64_t)*inc : *inc;
    qreal norm = 0;
    for (int64_t i = 0; i < *n; ++i) {
        xcomplex value = x[i * stride];
        norm = hypotl(hypotl(norm, creall(value)), cimagl(value));
    }
    return norm;
}

#define SCAL(NAME, TYPE, ALPHA)                                                \
    void NAME(const blasint *n, const ALPHA *alpha, TYPE *x,                   \
              const blasint *inc) {                                            \
        if (*n <= 0 || *inc <= 0 || *alpha == 1) return;                       \
        for (int64_t i = 0; i < *n; ++i) {                                     \
            int64_t index = i * *inc;                                          \
            x[index] = *alpha == 0 ? 0 : *alpha * x[index];                    \
        }                                                                      \
    }

SCAL(qscal_, qreal, qreal)
SCAL(xscal_, xcomplex, xcomplex)
SCAL(xqscal_, xcomplex, qreal)
