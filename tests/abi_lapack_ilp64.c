/* Compile with -DBISMUTH_ILP64 and link the ILP64 library, not the LP64 build. */
#include "bismuth.h"
#include "bismuth_lapacke.h"

#include <assert.h>
#include <math.h>

static void check_canary(const bismuth_int *slot) {
    assert(slot[0] == INT64_C(0x75308642fedcba98));
    assert(slot[2] == INT64_C(0x75308642fedcba98));
}

int main(void) {
    _Static_assert(sizeof(bismuth_int) == 8, "ILP64 is required");
    const bismuth_int one = 1, two = 2, huge = INT64_C(1) << 34, query = -1;
    const bismuth_int canary = INT64_C(0x75308642fedcba98);
    bismuth_int info[] = {canary, canary, canary};
    bismuth_int piv[] = {canary, canary, canary};
    double a = 4;
    dgetrf_(&one, &one, &a, &huge, &piv[1], &info[1]);
    assert(info[1] == 0 && piv[1] == 1 && a == 4);
    check_canary(info);
    check_canary(piv);

    double work = -9;
    dgetri_(&one, NULL, &huge, NULL, &work, &query, &info[1]);
    assert(info[1] == 0 && work >= 1);
    check_canary(info);
    dgetri_(&one, &a, &huge, &piv[1], &work, &one, &info[1]);
    assert(info[1] == 0 && a == .25);

    double z[] = {4, NAN}, rhs[] = {8, 4};
    const char lower = 'l';
    zposv_(&lower, &one, &one, z, &huge, rhs, &huge, &info[1]);
    assert(info[1] == 0 && z[0] == 2 && z[1] == 0 && rhs[0] == 2 && rhs[1] == 1);
    check_canary(info);
    zpotrf_(&lower, &huge, z, &one, &info[1]);
    assert(info[1] == -4);
    check_canary(info);

    for (int layout = LAPACK_ROW_MAJOR; layout <= LAPACK_COL_MAJOR; ++layout) {
        double coeff = 4;
        double answer = 12;
        piv[1] = canary;
        assert(LAPACKE_dgetrf(layout, one, one, &coeff, huge, &piv[1]) == 0);
        assert(piv[1] == 1);
        assert(LAPACKE_dgetrs_work(layout, 'N', one, one, &coeff, huge, &piv[1], &answer, huge) == 0);
        assert(answer == 3);
        work = -9;
        assert(LAPACKE_dgetri_work(layout, one, NULL, huge, NULL, &work, query) == 0 && work >= 1);
        assert(LAPACKE_dgetri(layout, one, &coeff, huge, &piv[1]) == 0 && coeff == .25);
        check_canary(piv);

        lapack_complex_double ca = 16, cb = 48;
        assert(LAPACKE_zposv_work(layout, 'L', one, one, &ca, huge, &cb, huge) == 0);
        assert(ca == 4 && cb == 3);
        assert(LAPACKE_zpotrf_work(layout, 'U', two, &ca, INT64_MAX) == -4);
        assert(LAPACKE_dgetrf_work(layout, huge, huge, &coeff, one, &piv[1]) == -5);
    }
    return 0;
}
