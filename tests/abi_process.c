/* Calls at the edges of a process: in exit handlers and after fork, or first from a thread tied to one CPU; and a
 * program that brings its own xerbla_, or another function with a name of the library. */
#include "bismuth.h"
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

enum { N = 300 };

/* A = n I + ones: its square, its Cholesky factor and a solve with that factor are known. */
static int works(void) {
    double *a = malloc(sizeof(double[N * N])), *c = malloc(sizeof(double[N * N])), x[N];
    int n = N, info = 1, good;
    for (int i = 0; i < N * N; i++) a[i] = 1 + (i % (N + 1) ? 0 : N);
    for (int i = 0; i < N; i++) x[i] = 2 * N;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1, a, N, a, N, 0, c, N);
    good = c[0] == (N + 1.) * (N + 1) + N - 1 && c[1] == 3 * N && c[N * N - 2] == 3 * N;
    dpotrf_("L", &n, a, &n, &info);
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, N, 1, 1, a, N, x, N);
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit, N, 1, 1, a, N, x, N);
    good = good && info == 0 && fabs(x[0] - 1) < 1e-13 && fabs(x[N - 1] - 1) < 1e-13;
    free(a);
    free(c);
    return good;
}

static void late(void) {
    if (!works()) {
        fputs("wrong result in an exit handler\n", stderr);
        _exit(1);
    }
}

static atomic_int stop;
static void *busy(void *unused) {
    while (!stop) works();
    return unused;
}

/* The child has one thread. The parent's workers are missing there, and locks may be held by threads it never had. */
static int forks(int count) {
    int status = 0;
    for (int i = 0; i < count && status == 0; i++) {
        pid_t child = fork();
        if (child == 0) {
            alarm(20);
            _exit(works() ? 0 : 1);
        }
        if (child < 0 || waitpid(child, &status, 0) != child) return 0;
    }
    return status == 0;
}

/* Exit status: number of threads for a first caller that may use all CPUs, or only the one it runs on. */
static void *first(void *tied) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(sched_getcpu(), &set);
    if (tied) pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    int threads = openblas_get_num_threads();
    works();
    _exit(threads > 1 && (openblas_getaffinity(0, sizeof set, &set) != 0 || CPU_COUNT(&set) == 1) ? 0 : threads);
}
static int threads_of(void *tied) {
    int status = 0;
    pthread_t caller;
    pid_t child = fork();
    if (child == 0 && pthread_create(&caller, NULL, first, tied) == 0) pthread_join(caller, NULL);
    if (child == 0) _exit(0);
    return waitpid(child, &status, 0) == child && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/* Without memory for their fast paths products use slower ones. A solver says so, and the program goes on. */
static int survives_lack_of_memory(void) {
    enum { LARGE = 1500 };
    double *a = calloc(LARGE * LARGE, sizeof *a), *b = calloc(LARGE * LARGE, sizeof *b), w[LARGE];
    long pages = 0;
    works();
    FILE *used = fopen("/proc/self/statm", "r");
    if (!a || !b || !used || fscanf(used, "%ld", &pages) != 1) return 0;
    fclose(used);
    struct rlimit limit = {(rlim_t)pages * (rlim_t)sysconf(_SC_PAGESIZE) + (16 << 20), RLIM_INFINITY};
    if (setrlimit(RLIMIT_AS, &limit) != 0) return 0;
    int n = LARGE, first = LAPACKE_dsyev(LAPACK_COL_MAJOR, 'V', 'L', n, a, n, w), info = 0;
    dgeqrf_(&n, &n, a, &n, w, (double[LARGE]){0}, &n, &info);
    return first <= LAPACK_WORK_MEMORY_ERROR && info == LAPACK_WORK_MEMORY_ERROR && works();
}

/* The library reports illegal arguments to the program's own routine of this name, if there is one. */
static char reported[64];
int xerbla_(char *name, int *info, int length) {
    size_t used = strlen(reported);
    snprintf(reported + used, sizeof reported - used, "%s%d;", name, length < 6 ? -1 : *info);
    return 0;
}

/* The library calls its own dgesv_, not this one, as if another BLAS were loaded. */
void dgesv_(const int *n, const int *nrhs, double *a, const int *lda, int *ipiv, double *b, const int *ldb, int *info) {
    (void)n, (void)nrhs, (void)a, (void)lda, (void)ipiv, (void)b, (void)ldb;
    *info = 77;
}

int main(void) {
    pthread_t other;
    int bad = -1, one = 1, info;
    double x = 0;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, bad, 1, 1, 1, &x, 1, &x, 1, 0, &x, 1);
    dgetrf_(&bad, &one, &x, &one, &one, &info);
    if (strcmp(reported, "DGEMM 3;DGETRF1;") != 0) return fprintf(stderr, "xerbla_ got \"%s\"\n", reported), 1;
    double two = 2;
    if (LAPACKE_dgesv(LAPACK_COL_MAJOR, 1, 1, &two, 1, &info, &x, 1) != 0) return fputs("calls a foreign dgesv_\n", stderr), 1;
    int all = threads_of(NULL), tied = threads_of(&other);
    if (all < 1 || tied != all) return fprintf(stderr, "%d threads, but %d after a call from a tied one\n", all, tied), 1;
    if (atexit(late) != 0 || !works()) return 1;
    if (!forks(2)) return fputs("no result in a forked child\n", stderr), 1;
    if (pthread_create(&other, NULL, busy, NULL) != 0) return 1;
    int good = forks(20), status = 1;
    stop = 1;
    pthread_join(other, NULL);
    if (!good) return fputs("no result in a child forked during a call\n", stderr), 1;
    pid_t child = fork();
    if (child == 0) _exit(survives_lack_of_memory() ? 0 : 1);
    if (child < 0 || waitpid(child, &status, 0) != child || status != 0) return fputs("no answer without memory\n", stderr), 1;
    puts("Process edge checks passed");
    return 0;
}
