/* The sparse solver through its C interface: both index bases, unsorted and repeated entries, wrong arguments. */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "bismuth.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(ok) do { if (!(ok)) { fprintf(stderr, "abi_sparse: line %d: %s\n", __LINE__, #ok); exit(1); } } while (0)
enum { M = 70, N = M * M, K = 2, LD = N + 3 };
static bismuth_int start[N + 1], col[6 * N];
static double val[6 * N], b[K * LD], x[K * LD];
static double complex zval[6 * N], zb[K * LD], zx[K * LD];

/* 5-point grid with a shift, entries in falling order, the diagonal split in two. */
static void fill(int base) {
    int e = 0;
    for (int i = 0; i < N; i++) {
        start[i] = e + base;
        const int to[6] = {i + M, i + 1, i, i, i - 1, i - M};
        const int on[6] = {i + M < N, i % M + 1 < M, 1, 1, i % M > 0, i >= M};
        for (int d = 0; d < 6; d++) if (on[d]) {
            col[e] = to[d] + base;
            val[e] = d == 2 ? 3.0 : d == 3 ? 1.01 : -1.0;
            zval[e] = val[e] * (0.6 + 0.8 * I) + (d == 2 ? 0.3 * I : 0);
            e++;
        }
    }
    start[N] = e + base;
}
static double worst(int base, int columns, int complex_numbers) {
    double most = 0;
    for (int l = 0; l < columns; l++) {
        double r2 = 0, b2 = 0;
        for (int i = 0; i < N; i++) {
            double complex r = complex_numbers ? zb[l * LD + i] : b[l * LD + i];
            b2 += creal(r * conj(r));
            for (bismuth_int e = start[i] - base; e < start[i + 1] - base; e++) {
                const bismuth_int at = l * LD + col[e] - base;
                r -= complex_numbers ? zval[e] * zx[at] : val[e] * x[at];
            }
            r2 += creal(r * conj(r));
        }
        most = fmax(most, sqrt(r2 / b2));
    }
    return most;
}
int main(void) {
    for (int i = 0; i < K * LD; i++) { b[i] = sin(i * 1.7); zb[i] = b[i] + I * cos(i * 0.9); x[i] = 7; }
    bismuth_int steps = -1;
    double res = -1;
    for (int base = 0; base < 2; base++) {
        fill(base);
        CHECK(bismuth_dsparse_solve(N, K, start, col, val, b, LD, x, LD, 1e-10, 1000, &steps, &res) == 0);
        CHECK(steps > 0 && res <= 1e-10 && worst(base, K, 0) <= 1.01e-10);
        CHECK(x[N] == 7 && x[LD - 1] == 7 && x[2 * LD - 1] == 7); /* the gap between the columns is left alone */
        CHECK(bismuth_zsparse_solve(N, K, start, col, zval, zb, LD, zx, LD, 1e-10, 1000, NULL, NULL) == 0);
        CHECK(worst(base, K, 1) <= 1.01e-10);
    }
    /* Too few steps are reported, not hidden (smaller systems than this go to the dense solver instead). */
    CHECK(bismuth_dsparse_solve(N, 1, start, col, val, b, N, x, N, 1e-10, 2, &steps, &res) == 1 && steps == 2 && res > 1e-10);
    for (int i = 0; i < N; i++) x[i] = b[i]; /* in place */
    CHECK(bismuth_dsparse_solve(N, 1, start, col, val, x, N, x, N, 1e-10, 1000, NULL, NULL) == 0 && worst(1, 1, 0) <= 1.01e-10);
    CHECK(bismuth_dsparse_solve(0, 1, start, col, val, b, 1, x, 1, 1e-10, 10, &steps, &res) == 0 && res == 0);
    char *odd = malloc(5 * (sizeof start + sizeof col + sizeof zval + sizeof zb)), *at[5]; /* the same bits from odd addresses */
    const void *from[5] = {start, col, zval, zb, zx};
    size_t size[5] = {sizeof start, sizeof col, sizeof zval, sizeof zb, sizeof zx};
    CHECK(odd && bismuth_zsparse_solve(N, K, start, col, zval, zb, LD, zx, LD, 1e-10, 1000, NULL, NULL) == 0);
    for (size_t i = 0, used = 1; i < 5; used += size[i++] | 1) {
        if (((uintptr_t)(at[i] = odd + used) & 1) == 0) at[i]++, used++;
        memcpy(at[i], from[i], size[i]);
    }
    memset(at[4], 0, N * sizeof *zx);
    CHECK(bismuth_zsparse_solve(N, K, (void *)at[0], (void *)at[1], (void *)at[2], (void *)at[3], LD, (void *)at[4], LD, 1e-10, 1000, NULL, NULL) == 0);
    CHECK(memcmp(at[4], zx, sizeof zx) == 0);
    free(odd);
    b[0] = NAN; /* a column without an answer shows, also before one that has an answer */
    CHECK(bismuth_dsparse_solve(N, K, start, col, val, b, LD, x, LD, 1e-10, 1000, NULL, &res) == 1 && isnan(res));
    b[0] = 0;
#define BAD(want, ...) CHECK(bismuth_dsparse_solve(__VA_ARGS__, NULL, NULL) == -(want))
    BAD(1, -1, 1, start, col, val, b, N, x, N, 1e-10, 10);
    BAD(2, N, -1, start, col, val, b, N, x, N, 1e-10, 10);
    BAD(3, N, 1, NULL, col, val, b, N, x, N, 1e-10, 10);
    BAD(4, N, 1, start, NULL, val, b, N, x, N, 1e-10, 10);
    BAD(5, N, 1, start, col, NULL, b, N, x, N, 1e-10, 10);
    BAD(6, N, 1, start, col, val, NULL, N, x, N, 1e-10, 10);
    BAD(7, N, 1, start, col, val, b, N - 1, x, N, 1e-10, 10);
    BAD(8, N, 1, start, col, val, b, N, NULL, N, 1e-10, 10);
    BAD(9, N, 1, start, col, val, b, N, x, N - 1, 1e-10, 10);
    BAD(10, N, 1, start, col, val, b, N, x, N, 0.0, 10);
    BAD(11, N, 1, start, col, val, b, N, x, N, 1e-10, -1);
    col[3] = N + 1; /* counted from 1, the last column is N */
    BAD(4, N, 1, start, col, val, b, N, x, N, 1e-10, 10);
    start[5] = start[6] + 1;
    BAD(3, N, 1, start, col, val, b, N, x, N, 1e-10, 10);
    puts("abi_sparse: ok");
    return 0;
}
