/* Link to Bismuth (or OpenBLAS for the LP64 reference run). */
#include <assert.h>
#include <string.h>
#include "bismuth.h"
#include "bismuth_diagnostic.h"

static unsigned calls;
static bismuth_int arg;
static size_t length;
static char routine[32];

static void record(const char *name, const bismuth_int *info, size_t len) {
    /* A callback can change the handler without deadlocking. */
    assert(openblas_set_xerbla(record) == record);
    ++calls;
    arg = *info;
    length = len;
    assert(len < sizeof routine);
    if (len) {
        memcpy(routine, name, len);
    }
    routine[len] = '\0';
}

static void expect(const char *name, bismuth_int info) {
    assert(calls == 1);
    assert(length == strlen(name) && !strcmp(routine, name));
    assert(arg == info);
    calls = 0;
}

/* Written for the names in cblas.h. */
static CBLAS_INDEX largest(const enum CBLAS_ORDER order, const enum CBLAS_TRANSPOSE trans, blasint n) {
    double a[] = {1, 0, 0, 1}, x[] = {1, 2}, y[2];
    cblas_dgemv(order, trans, n, n, 1, a, n, x, 1, 0, y, 1);
    return cblas_idamax(n, y, 1);
}

int main(void) {
    assert(largest(CblasRowMajor, CblasNoTrans, 2) == 1);
    openblas_xerbla_handler initial = openblas_set_xerbla(record);
    assert(initial && initial != record);
    bismuth_int large_info = sizeof(bismuth_int) == 8 ? INT64_C(0x100000005) : 5;
    char name[] = {'T', 'E', 'S', 'T', ' ', 'x'};
    assert(xerbla_(name, &large_info, 5) == 0);
    expect("TEST ", large_info);
    assert(xerbla_("XYZ", &large_info, 4) == 0);
    expect("XYZ", large_info);
    assert(xerbla_(name, &large_info, -1) == 0);
    expect("", large_info);
    assert(xerbla_(NULL, &large_info, 5) == 0);
    expect("", large_info);

    double output = 7.0;
    cblas_dgemm(101, 999, 111, 1, 1, 1, 0.0, NULL, 1, NULL, 1, 0.0, &output, 1);
    expect("DGEMM ", 2);
    cblas_dgemm(102, 111, 111, -1, 0, 0, 0.0, NULL, 0, NULL, 0, 0.0, &output, 0);
    expect("DGEMM ", 3);
    cblas_dgemv(101, 111, 1, -1, 0.0, NULL, 1, NULL, 1, 0.0, &output, 1);
    expect("DGEMV ", 2);
    cblas_dtrmv(999, 121, 111, 132, 0, NULL, 1, &output, 1);
    expect("DTRMV ", 0);
    cblas_dspr(102, 121, 0, 0.0, NULL, 0, &output);
    expect("DSPR  ", 5);
    cblas_zhpr2(101, 121, 0, (double[]){0.0, 0.0}, NULL, 0, NULL, 1, NULL);
    expect("ZHPR2 ", 7);
    cblas_dgemv(102, 111, 0, 0, 0.0, NULL, 1, NULL, 1, 0.0, &output, 1);
    assert(calls == 0 && output == 7.0);

    bismuth_int zero = 0, one = 1, negative = -1;
    double alpha = 0.0, beta = 1.0;
    dgemm_("N", "?", &zero, &zero, &zero, &alpha, NULL, &one, NULL, &one, &beta, &output, &one);
    expect("DGEMM ", 2);
    dgemv_("N", &zero, &negative, &alpha, NULL, &one, NULL, &one, &beta, &output, &one);
    expect("DGEMV ", 3);

    cblas_dgeadd(102, 111, 111, -1, 0, 0.0, NULL, 1, 0.0, &output, 1);
    expect("DGEADD ", 1);
    cblas_dgeadd(102, 999, 111, 1, 1, 1.0, &alpha, 1, 0.0, &output, 1);
    expect("DGEADD ", 9);
    cblas_dgeadd(101, 112, 0, 1, 1, 1.0, &alpha, 1, 0.0, &output, 1);
    expect("DGEADD ", 10);
    cblas_dimatcopy(102, 111, 1, 1, 0.0, &output, 1, 0);
    expect("DIMATCOPY", 8);
    cblas_dgemmt(101, 121, 111, 999, 1, 1, 0.0, NULL, 1, NULL, 1, 0.0, &output, 1);
    expect("DGEMMT ", 3);
    cblas_dgemmt(101, 121, 111, 111, 3, 2, 0.0, NULL, 1, NULL, 1, 0.0, &output, 3);
    expect("DGEMMT ", 10);
    cblas_dgemmt(102, 121, 111, 111, 3, 2, 0.0, NULL, 1, NULL, 1, 0.0, &output, 3);
    expect("DGEMMT ", 8);
    dgemmtr_("?", "N", "N", &one, &one, &alpha, NULL, &one, NULL, &one, &beta, &output, &one);
    expect("DGEMMTR", 1);
    cblas_zgemm3m(102, 111, 111, -1, 1, 0, NULL, NULL, 0, NULL, 0, NULL, NULL, 0);
    expect("ZGEMM3M ", 3);
    cblas_dgemm_batch_strided(101, 111, 999, 1, 1, 0, 0.0, NULL, 1, 0, NULL, 1, 0, 0.0, &output, 1, 0, 1);
    expect("DGEMM_BATCH_STRIDED ", 1);

    int ops[] = {111, 111};
    bismuth_int dims[] = {1, -1}, strides[] = {1, 1};
    double factors[] = {0.0, 0.0};
    const double *input[] = {&output, &output};
    double *outputs[] = {&output, &output};
    cblas_dgemm_batch(102, ops, ops, dims, strides, strides, factors, input, strides,
                     input, strides, factors, outputs, strides, 2, strides);
    expect("DGEMM_BATCH ", 3);
    dims[1] = 1;
    cblas_dgemm_batch(102, ops, ops, dims, strides, strides, factors, input, strides,
                     input, strides, factors, outputs, strides, 2, (bismuth_int[]){1, -1});
    expect("DGEMM_BATCH ", 15);
    assert(output == 7.0);

    bismuth_int info = 0;
    dgetrf_(&negative, &one, &output, &one, NULL, &info);
    assert(info == -1 && output == 7.0);
    expect("DGETRF", 1);
    output = 0.0;
    bismuth_int pivot = 0;
    dgetrf_(&one, &one, &output, &one, &pivot, &info);
    assert(info == 1 && calls == 0);

    assert(openblas_set_xerbla(NULL) == record);
    assert(openblas_set_xerbla(initial) == initial);
    return 0;
}
