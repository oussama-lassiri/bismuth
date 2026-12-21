#include "bismuth.h"
#include <assert.h>
#include <pthread.h>
#include <stdlib.h>

static size_t *token;
static size_t stale;
static int cancel_next;
static int use_stale;
static int scheduled;

static void *request_cancel(void *arg) {
    openblas_cancel(token, *(const size_t *)arg);
    return NULL;
}

static void schedule(int sync, openblas_dojob_callback run, int jobs,
                     size_t stride, void *data, int run_data) {
    assert(sync == 1 && jobs > 1);
    ++scheduled;
    /* A complex GEMM can reach this callback with its own TLS scratch borrowed. */
    const double one[] = {1., 0.}, zero[] = {0., 0.};
    const double x[] = {2., 1.}, y[] = {3., -1.};
    double z[] = {0., 0.};
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1,
                one, x, 1, y, 1, zero, z, 1);
    assert(z[0] == 7. && z[1] == 1.);
    for (int i = 0; i < jobs; ++i) run(0, (char *)data + i * stride, run_data);
    if (!cancel_next) return;
    cancel_next = 0;
    const size_t active = __atomic_load_n(token, __ATOMIC_ACQUIRE);
    assert(active > 0 && (active & 1) == 0);
    const size_t generation = use_stale ? stale : active;
    pthread_t canceller;
    assert(pthread_create(&canceller, NULL, request_cancel, (void *)&generation) == 0);
    assert(pthread_join(canceller, NULL) == 0);
    assert(__atomic_load_n(token, __ATOMIC_ACQUIRE) == (active | (size_t)!use_stale));
    if (!use_stale) stale = generation;
}

static void check_complex_reentry(void) {
    enum { N = 128 };
    double (*a)[2] = malloc(N * N * sizeof *a), (*b)[2] = malloc(N * N * sizeof *b);
    double (*c)[2] = malloc(N * N * sizeof *c);
    assert(a && b && c);
    for (int i = 0; i < N * N; ++i) {
        a[i][0] = 2.; a[i][1] = 1.;
        b[i][0] = 3.; b[i][1] = -1.;
    }
    const double one[] = {1., 0.}, zero[] = {0., 0.};
    const int before = scheduled;
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, N, N,
                one, a, N, b, N, zero, c, N);
    assert(scheduled > before);
    for (int i = 0; i < N * N; ++i) assert(c[i][0] == 7 * N && c[i][1] == N);
    free(a);
    free(b);
    free(c);
}

int main(void) {
    openblas_set_num_threads(2);
    if (openblas_get_num_threads() < 2) return 77;
    openblas_set_threads_callback_function(schedule);
    check_complex_reentry();

    token = openblas_cancel_token();
    assert(token && token == openblas_cancel_token());
    openblas_cancel(NULL, 0);

    /* A large dot must apply alpha after the full reduction, not per K block. */
    double large_a[257][2] = {{1e308, 0.}}, large_b[257][2] = {{1., 0.}};
    large_a[256][0] = -1e308;
    large_b[256][0] = 1.;
    const double two[] = {2., 0.}, zero[] = {0., 0.};
    double product[2];
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 257,
                two, large_a, 1, large_b, 257, zero, product, 1);
    assert(product[0] == 0. && product[1] == 0.);

    enum { N = 520 };
    int accelerated = 0;
#if defined(__x86_64__)
    accelerated = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    /* On the portable backend a padded input hands staging work to the scheduler. */
    const bismuth_int lda = accelerated ? N : N + 1;
    double *a = malloc(lda * N * sizeof *a), *b = malloc(N * N * sizeof *b);
    double *c = malloc(N * N * sizeof *c);
    assert(a && b && c);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            a[j * lda + i] = i % 3 + 1.;
            b[i * N + j] = j % 5 + 1.;
            c[i * N + j] = 3.;
        }

    cancel_next = 1;
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, N, N, N, 1., a, lda, b, N, 1., c, N);
    assert(!cancel_next && c[N * N - 1] == 3.);
    if (accelerated) assert(c[0] == N + 3.);

    for (int i = 0; i < N * N; ++i) c[i] = 3.;
    use_stale = cancel_next = 1;
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, N, N, N, 1., a, lda, b, N, 2., c, N);
    assert(!cancel_next && __atomic_load_n(token, __ATOMIC_ACQUIRE) != stale);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            assert(c[i * N + j] == N * (i % 3 + 1) * (j % 5 + 1) + 6.);

    openblas_set_threads_callback_function(NULL);
    free(a);
    free(b);
    free(c);
}
