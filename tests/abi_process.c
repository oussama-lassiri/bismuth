/* Calls at the edges of a process: in exit handlers and after fork. */
#include "bismuth.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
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
static int forks(void) {
    int status = 0;
    for (int i = 0; i < 30 && status == 0; i++) {
        pid_t child = fork();
        if (child == 0) {
            alarm(20);
            _exit(works() ? 0 : 1);
        }
        if (child < 0 || waitpid(child, &status, 0) != child) return 0;
    }
    return status == 0;
}

int main(void) {
    pthread_t other;
    if (atexit(late) != 0 || !works()) return 1;
    if (!forks()) return fputs("no result in a forked child\n", stderr), 1;
    if (pthread_create(&other, NULL, busy, NULL) != 0) return 1;
    int good = forks();
    stop = 1;
    pthread_join(other, NULL);
    if (!good) return fputs("no result in a child forked during a call\n", stderr), 1;
    puts("Process edge checks passed");
    return 0;
}
