/* Calls at the edges of a process: in exit handlers and after fork, or first from a thread tied to one CPU; and a
 * program that brings its own xerbla_, or another function with a name of the library. */
#include "bismuth.h"
#include <dlfcn.h>
#include <malloc.h>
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
/* A child that may use one CPU has one thread, whatever its parent had or asked for. */
static int one_cpu(void) {
    int status = 1;
    pid_t child = fork();
    if (child == 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(sched_getcpu(), &set);
        sched_setaffinity(0, sizeof set, &set);
        _exit(openblas_get_num_threads() != 1 || openblas_set_num_threads_local(3) != 1 || openblas_get_num_threads() != 1 || !works());
    }
    return child > 0 && waitpid(child, &status, 0) == child && status == 0;
}
static int threads_of(void *tied) {
    int status = 0;
    pthread_t caller;
    pid_t child = fork();
    if (child == 0 && pthread_create(&caller, NULL, first, tied) == 0) pthread_join(caller, NULL);
    if (child == 0) _exit(0);
    return waitpid(child, &status, 0) == child && WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/* The library's first call waits here while hold is 2, before it starts a thread or, if early is set, before it asks to
 * be told of forks (pthread_atfork calls __register_atfork in glibc). So a fork can catch it halfway. */
static atomic_int hold, early;
static void halfway(int registers) { if (hold == 1 && early == registers) for (hold = 2; hold == 2;) usleep(50); }
int pthread_create(pthread_t *thread, const pthread_attr_t *attributes, void *(*run)(void *), void *data) {
    static int (*real)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
    if (!real) *(void **)&real = dlsym(RTLD_NEXT, "pthread_create");
    halfway(0);
    return real(thread, attributes, run, data);
}
typedef void (*handler)(void);
int __register_atfork(handler prepare, handler parent, handler child, void *object) {
    int (*real)(handler, handler, handler, void *);
    *(void **)&real = dlsym(RTLD_NEXT, "__register_atfork");
    halfway(1);
    return real(prepare, parent, child, object);
}
static void *begin(void *unused) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(sched_getcpu(), &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    hold = 1;
    openblas_get_num_threads();
    hold = 0;
    return unused;
}
static int forks_during_first_call(int registers) {
    pthread_t caller;
    early = registers;
    if (pthread_create(&caller, NULL, begin, NULL) != 0) return 0;
    while (hold != 2 && pthread_tryjoin_np(caller, NULL) != 0) usleep(50);
    int held = hold == 2, good = works() && forks(1);
    hold = 0;
    return good && (!held || pthread_join(caller, NULL) == 0);
}

/* From now on the library may use this many more KiB. */
static int leave(int kibibytes) {
    long pages = 0;
    FILE *used = fopen("/proc/self/statm", "r");
    if (!used || fscanf(used, "%ld", &pages) != 1) return 0;
    fclose(used);
    struct rlimit limit = {(rlim_t)pages * (rlim_t)sysconf(_SC_PAGESIZE) + ((rlim_t)kibibytes << 10), RLIM_INFINITY};
    return setrlimit(RLIMIT_AS, &limit) == 0;
}
/* A wide product, whose last rows are finished in a store of their own of 7.4 MiB, besides 15 MiB of copies. */
static int wide(int room) {
    enum { ROWS = 9, COLUMNS = 60000, INNER = 16 };
    static double a[ROWS * INNER], b[INNER * COLUMNS], c[ROWS * COLUMNS];
    a[0] = 2, b[0] = 3, a[ROWS * INNER - 1] = 4, b[INNER * COLUMNS - 1] = 5;
    openblas_set_num_threads(2);
    if (!works() || !leave(room << 10)) return 0;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, ROWS, COLUMNS, INNER, 1, a, ROWS, b, INNER, 0, c, ROWS);
    return c[0] == 6 && c[ROWS * COLUMNS - 1] == 20;
}
/* The copies of the operands that stay behind take at most 128 MiB, also when rounding up to whole tiles exceeds it. */
static int bounded(int rows) {
    enum { COLUMNS = 6, INNER = 384 };
    double *a = calloc((size_t)rows * INNER, sizeof *a), *b = calloc(COLUMNS * INNER, sizeof *b), *c = malloc(sizeof(double[COLUMNS]) * rows);
    if (!a || !b || !c) return 0;
    a[0] = 2, b[0] = 3;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, rows, COLUMNS, INNER, 1, a, rows, b, INNER, 0, c, rows);
    size_t kept = bismuth_trim_scratch();
    return c[0] == 6 && (openblas_get_num_threads() == 1 || kept > 32 << 20) && kept <= 128 << 20;
}
/* Products do without their fast paths, solvers may say that they cannot work. */
static int answered(int info) { return info == 0 || info == LAPACK_WORK_MEMORY_ERROR || info == LAPACK_TRANSPOSE_MEMORY_ERROR; }
/* One equation for many right-hand sides, so that the lists with a number for each of them count. */
static int many(int kibibytes) {
    enum { SIDES = 1 << 17 };
    static double b[SIDES], w[SIDES + 1];
    int one = 1, sides = SIDES, room = SIDES + 1, info = 1;
    double a = 2;
    b[SIDES - 1] = 6;
    openblas_set_num_threads(1);
    if (!leave(kibibytes)) return 0;
    dgels_("N", &one, &one, &sides, &a, &one, b, &one, w, &room, &info);
    return answered(info) && (info != 0 || (b[0] == 0 && b[SIDES - 1] == 3));
}
/* Large enough for the store of the rows above the update, which is taken in the middle of the factorization. */
static int factors(int room) {
    enum { N = 3000 };
    double *a = calloc(N * N, sizeof *a);
    static int pivot[N];
    int n = N, info = 1;
    if (!a) return 0;
    for (int i = 0; i < N; i++) a[i * (N + 1)] = 1;
    openblas_set_num_threads(2);
    if (!works() || !leave(room << 10)) return 0;
    dgetrf_(&n, &n, a, &n, pivot, &info);
    return answered(info);
}
/* Many right-hand sides, whose solved half is copied for the update of the other. */
static int solves(int kibibytes) {
    enum { N = 200, SIDES = 20000 };
    double *a = calloc(N * N, sizeof *a), *b = calloc((size_t)N * SIDES, sizeof *b);
    int n = N, sides = SIDES, pivot[N], good = 1, info = 1;
    if (!a || !b) return 0;
    for (int i = 0; i < N; i++) a[i * (N + 1)] = 1, pivot[i] = i + 1;
    memset(b, 0, sizeof(double[N]) * SIDES);
    openblas_set_num_threads(1);
    if (!leave(kibibytes)) return 0;
    dpotrs_("L", &n, &sides, a, &n, b, &n, &info), good &= answered(info);
    dpotrs_("U", &n, &sides, a, &n, b, &n, &info), good &= answered(info);
    dgetrs_("T", &n, &sides, a, &n, pivot, b, &n, &info), good &= answered(info);
    return good;
}
static int survives_lack_of_memory(int room) {
    enum { LARGE = 1500, SMALL = 300, HALF = 700 };
    size_t bytes = sizeof(double[LARGE * LARGE]);
    double *a = calloc(1, bytes), *b = malloc(bytes), *c = malloc(bytes), *w = malloc(bytes), two[2] = {2, 0};
    openblas_set_num_threads(2); /* each thread keeps a few hundred KiB of its own */
    if (!a || !b || !c || !w || !works()) return 0;
    for (int i = 0; i < LARGE * LARGE; i++) b[i] = i % 1009;
    for (int i = 0; i < LARGE; i++) a[i * (LARGE + 1)] = 1;
    memset(c, 0, bytes), memset(w, 0, bytes);
    if (!leave(room << 10)) return 0;
    int n = SMALL, good = 1, info = 0;
    good &= answered(LAPACKE_dsyev(LAPACK_COL_MAJOR, 'V', 'L', n, a, LARGE, w));
    good &= answered(LAPACKE_dgeev(LAPACK_COL_MAJOR, 'V', 'V', n, a, LARGE, w, w + n, c, n, c + n * n, n));
    good &= answered(LAPACKE_dgesvd(LAPACK_COL_MAJOR, 'A', 'A', n, n, a, LARGE, w, c, n, c + n * n, n, w + n));
    if (room < 16) return good;
    n = LARGE;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, a, n, b, n, 0, c, n); /* would like 37 MB */
    good &= memcmp(b, c, bytes) == 0;
    for (int i = 0; i < HALF; i++) for (int j = 0; j < HALF; j++) a[2 * (i + j * HALF)] = i == j, a[2 * (i + j * HALF) + 1] = 0;
    cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, HALF, HALF, HALF, two, a, HALF, b, HALF, (double[2]){0}, c, HALF); /* 35 MB */
    for (int i = 0; i < 2 * HALF * HALF; i++) good &= c[i] == 2 * b[i];
    n = LARGE, dgeqrf_(&n, &n, b, &n, w, w + n, &n, &info);
    return good && info == LAPACK_WORK_MEMORY_ERROR && works();
}

/* The library reports illegal arguments to the program's own routine of this name, if there is one. */
static char reported[64];
int xerbla_(char *name, int *info, int length) {
    size_t used = strlen(reported);
    snprintf(reported + used, sizeof reported - used, "%s%d;", name, length < 6 ? -1 : *info);
    return 0;
}

/* A lack of memory inside a solver is no illegal argument. */
static int silent(int kibibytes) {
    enum { N = 1000 };
    double *a = calloc(N * N, sizeof *a), b[N] = {0};
    int n = N, one = 1, info = 1;
    if (!a) return 0;
    for (int i = 0; i < N; i++) a[i * (N + 1)] = 1;
    openblas_set_num_threads(1);
    if (!leave(kibibytes)) return 0;
    reported[0] = 0;
    dposv_("L", &n, &one, a, &n, b, &n, &info);
    return answered(info) && !reported[0];
}

/* LAPACKE functions report a wrong argument as the Fortran routine does, which counts without the layout. */
static int reports(int status, const char *name, int argument) {
    char want[64];
    snprintf(want, sizeof want, "%s%d;", name, argument);
    int good = status == -argument - 1 && strcmp(reported, want) == 0;
    if (!good) fprintf(stderr, "%s: status %d, xerbla_ got \"%s\", not \"%s\"\n", name, status, reported, want);
    reported[0] = 0;
    return good;
}
static int lapacke_reports(void) {
    double a[16] = {1, 0, 0, 0, 0, 1}, b[8] = {0}, w[8] = {0}, rcond, nan = NAN;
    int p[4], good = 1;
    reported[0] = 0;
    for (int order = LAPACK_ROW_MAJOR; order <= LAPACK_COL_MAJOR; order++) {
        good &= reports(LAPACKE_dgetrf(order, -1, 1, a, 1, p), "DGETRF", 1);
        good &= reports(LAPACKE_dgetri(order, -1, a, 2, p), "DGETRI", 1);
        good &= reports(LAPACKE_dgetri(order, 2, a, 1, p), "DGETRI", 3);
        good &= reports(LAPACKE_dgesv_work(order, 2, -1, a, 2, p, b, 2), "DGESV ", 2);
        good &= reports(LAPACKE_dpotrf(order, 'X', 2, a, 2), "DPOTRF", 1);
        good &= reports(LAPACKE_dgeqrf(order, 2, 2, a, 1, w), "DGEQRF", 4);
        good &= reports(LAPACKE_dorgqr(order, 2, 2, 3, a, 2, w), "DORGQR", 3);
        good &= reports(LAPACKE_dgels(order, 'X', 2, 2, 1, a, 2, b, 2), "DGELS ", 1);
        good &= reports(LAPACKE_dsyev(order, 'V', 'U', -2, a, 2, w), "DSYEV ", 3);
        good &= reports(LAPACKE_dsygv(order, 4, 'V', 'U', 2, a, 2, b, 2, w), "DSYGV ", 1);
        good &= reports(LAPACKE_dgeev(order, 'V', 'V', 2, a, 1, w, w + 2, b, 2, b + 4, 2), "DGEEV ", 5);
        good &= reports(LAPACKE_dgesvd(order, 'X', 'A', 2, 2, a, 2, w, b, 2, b + 4, 2, w + 2), "DGESVD", 1);
        good &= reports(LAPACKE_dgecon(order, '1', 2, a, 2, -1, &rcond), "DGECON", 5);
        good &= reports(LAPACKE_dsytrf(order, 'U', -2, a, 2, p), "DSYTRF", 2);
        good &= reports(LAPACKE_dgbtrf(order, 4, 4, 1, 1, a, 1, p), "DGBTRF", 6);
        good &= reports(LAPACKE_dgtsv(order, 2, -1, w, w, w, b, 2), "DGTSV ", 2);
        good &= LAPACKE_dgetrf(order, 1, 1, &nan, 1, p) == -4 && LAPACKE_dgecon(order, '1', 2, a, 2, NAN, &rcond) == -6 && !reported[0];
    }
    /* Without a layout both count alike. */
    good &= LAPACKE_dgttrf(4, w, NULL, w, w, p) == -3 && LAPACKE_dgttrf_work(4, w, NULL, w, w, p) == -3 && strcmp(reported, "DGTTRF3;DGTTRF3;") == 0;
    reported[0] = 0;
    return good && LAPACKE_dgetrf(7, 1, 1, a, 1, p) == -1 && !reported[0] && LAPACKE_dgttrf(-1, w, w, w, w, p) == -1 && strcmp(reported, "DGTTRF1;") == 0;
}

/* The library calls its own dgesv_, not this one, as if another BLAS were loaded. */
void dgesv_(const int *n, const int *nrhs, double *a, const int *lda, int *ipiv, double *b, const int *ldb, int *info) {
    (void)n, (void)nrhs, (void)a, (void)lda, (void)ipiv, (void)b, (void)ldb;
    *info = 77;
}

static int in_child(int (*test)(int), int with) {
    int status = 1;
    pid_t child = fork();
    if (child == 0) _exit(test(with) ? 0 : 1);
    return child > 0 && waitpid(child, &status, 0) == child ? status : -1;
}

int main(void) {
    mallopt(M_ARENA_MAX, 1), mallopt(M_MMAP_THRESHOLD, 1 << 17); /* no reserves that hide a lack of memory */
    pthread_t other;
    for (int registers = 0; registers < 2; registers++)
        if (in_child(forks_during_first_call, registers) != 0) return fputs("no result in a child forked during the first call\n", stderr), 1;
    int bad = -1, one = 1, info;
    double x = 0;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, bad, 1, 1, 1, &x, 1, &x, 1, 0, &x, 1);
    dgetrf_(&bad, &one, &x, &one, &one, &info);
    if (strcmp(reported, "DGEMM 3;DGETRF1;") != 0) return fprintf(stderr, "xerbla_ got \"%s\"\n", reported), 1;
    /* An infinite norm is no illegal argument: the estimate is 0. */
    double norm = INFINITY, rcond = 7, work[8];
    int iwork[2];
    dgecon_("1", &one, &x, &one, &norm, &rcond, work, iwork, &info);
    if (info != 0 || rcond != 0 || strcmp(reported, "DGEMM 3;DGETRF1;") != 0)
        return fprintf(stderr, "status %d, rcond %g, xerbla_ got \"%s\"\n", info, rcond, reported), 1;
    if (!lapacke_reports()) return fputs("wrong report of an illegal argument\n", stderr), 1;
    double two = 2;
    if (LAPACKE_dgesv(LAPACK_COL_MAJOR, 1, 1, &two, 1, &info, &x, 1) != 0) return fputs("calls a foreign dgesv_\n", stderr), 1;
    int all = threads_of(NULL), tied = threads_of(&other);
    if (all < 1 || tied != all) return fprintf(stderr, "%d threads, but %d after a call from a tied one\n", all, tied), 1;
    for (int rows = 21839; rows < 21841; rows++) if (in_child(bounded, rows) != 0) return fprintf(stderr, "wrong product with %d rows, or too much memory kept\n", rows), 1;
    if (atexit(late) != 0 || !works()) return 1;
    if (!forks(2)) return fputs("no result in a forked child\n", stderr), 1;
    if (!one_cpu()) return fputs("a child tied to one CPU has more threads\n", stderr), 1;
    if (pthread_create(&other, NULL, busy, NULL) != 0) return 1;
    int good = forks(20), status;
    stop = 1;
    pthread_join(other, NULL);
    if (!good) return fputs("no result in a child forked during a call\n", stderr), 1;
    for (int room = 1; room <= 28; room += room < 8 ? 1 : 2)
        if (((room <= 8 || room == 16) && (status = in_child(survives_lack_of_memory, room)) != 0) || (room > 8 && (status = in_child(wide, room)) != 0))
            return fprintf(stderr, "no answer with %d MiB: status %x\n", room, status), 1;
    for (int room = 1; room <= 24; room += room < 8 ? 1 : 4) if ((status = in_child(factors, room)) != 0) return fprintf(stderr, "no status of dgetrf_ with %d MiB: %x\n", room, status), 1;
    for (int room = 500; room <= 32000; room *= 2) if ((status = in_child(solves, room)) != 0) return fprintf(stderr, "no status of a solver with %d KiB: %x\n", room, status), 1;
    for (int room = 1000; room <= 8000; room += 200) if (in_child(many, room) != 0) return fprintf(stderr, "no status with %d KiB\n", room), 1;
    for (int room = 0; room <= 8000; room += 400) if (in_child(silent, room) != 0) return fprintf(stderr, "wrong report with %d KiB\n", room), 1;
    puts("Process edge checks passed");
    return 0;
}
