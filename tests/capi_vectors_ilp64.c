/* Compile with -DBISMUTH_ILP64 and link the ILP64 libbismuth.so. */
#include "bismuth.h"
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

int main(void) {
    _Static_assert(sizeof(bismuth_int) == 8, "wrong BLAS ABI");
    assert(strstr(openblas_get_config(), "USE64BITINT") != NULL);
    const bismuth_int one = 1, wide = INT64_C(1) << 32, negative = -wide;
    double x = 3, y = 5, result = 0;
    const double alpha = 2, beta = 0;
    assert(ddot_(&one, &x, &negative, &y, &wide) == 15);
    assert(idamax_(&one, &x, &wide) == 1);
    dgemm_("N", "N", &one, &one, &one, &alpha, &x, &wide, &y, &wide, &beta, &result, &wide);
    assert(result == 30);
    cblas_dgemv(102, 111, 1, 1, 2, &x, wide, &y, negative, 0, &result, wide);
    assert(result == 30);

    /* Valid integer argument values, but impossible matrix and vector byte extents. */
    cblas_dgemm(102, 111, 111, 1, 2, 1, 1, &x, wide, &y, INT64_MAX, 0, &result, 1);
    assert(result == 30);
    cblas_dcopy(2, &x, INT64_MAX, &result, 1);
    assert(result == 30);
    bismuth_int m = 1, n = 2, ld = INT64_MAX, ipiv = -1, info = -1;
    dgetrf_(&m, &n, &result, &ld, &ipiv, &info);
    assert(info == -4 && result == 30 && ipiv == -1);

    /* Query uses the wide dimensions without narrowing or dereferencing A, and rounds upward. */
    const bismuth_int query = -1, wanted = (INT64_C(1) << 53) + 1;
    dgetri_(&wanted, NULL, &wanted, NULL, &result, &query, &info);
    assert(info == 0 && (bismuth_int)result >= wanted);
}
