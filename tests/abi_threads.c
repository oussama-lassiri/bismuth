#include "bismuth.h"
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

static int dispatches;

struct Job {
    openblas_dojob_callback run;
    void *element;
    int data;
};

static void *run_second(void *arg) {
    const struct Job *job = arg;
    job->run(1, job->element, job->data);
    return NULL;
}

static void schedule(int sync, openblas_dojob_callback run, int jobs,
                     size_t stride, void *data, int run_data) {
    assert(sync == 1 && jobs == 2 && stride && data);
    ++dispatches;
    bismuth_trim_scratch(); /* Re-enters both native scratch caches. */
    double x = 2., y = 3., z;
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1,
                1., &x, 1, &y, 1, 0., &z, 1);
    assert(z == 6.);
    struct Job second = {run, (char *)data + stride, run_data};
    pthread_t worker;
    assert(pthread_create(&worker, NULL, run_second, &second) == 0);
    run(0, data, run_data);
    assert(pthread_join(worker, NULL) == 0);
}

static void check_affinity(const cpu_set_t *mask) {
    cpu_set_t worker, caller, target;
    assert(openblas_getaffinity(0, sizeof worker, &worker) == 0);
    assert(openblas_getaffinity(1, sizeof caller, &caller) == 0);
    assert(CPU_EQUAL(mask, &worker) && CPU_EQUAL(mask, &caller));
    errno = 0;
    assert(openblas_getaffinity(-1, sizeof worker, &worker) == -1 && errno == EINVAL);
    errno = 0;
    assert(openblas_setaffinity(2, sizeof caller, &caller) == -1 && errno == EINVAL);
    assert(openblas_getaffinity(0, 0, &worker) == EINVAL);
    assert(openblas_setaffinity(0, sizeof target, NULL) == EFAULT);
    CPU_ZERO(&target);
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, mask)) { CPU_SET(i, &target); break; }
    }
    assert(openblas_setaffinity(0, sizeof target, &target) == 0);
    assert(openblas_getaffinity(0, sizeof target, &worker) == 0 && CPU_EQUAL(&target, &worker));
    assert(sched_getaffinity(0, sizeof caller, &caller) == 0 && CPU_EQUAL(mask, &caller));
    DIR *tasks = opendir("/proc/self/task");
    assert(tasks);
    int observed = 0;
    for (struct dirent *entry; (entry = readdir(tasks)); ) {
        const int tid = atoi(entry->d_name);
        if (tid > 0 && tid != gettid() && sched_getaffinity(tid, sizeof worker, &worker) == 0) {
            observed += CPU_EQUAL(&target, &worker) != 0;
        }
    }
    assert(closedir(tasks) == 0);
    assert(observed == 1);
    cpu_set_t original_worker = *mask;
    assert(openblas_setaffinity(0, sizeof original_worker, &original_worker) == 0);
}

int main(void) {
    cpu_set_t host, mask;
    assert(sched_getaffinity(0, sizeof host, &host) == 0);
    CPU_ZERO(&mask);
    for (int i = 0; i < CPU_SETSIZE && CPU_COUNT(&mask) < 2; ++i)
        if (CPU_ISSET(i, &host)) CPU_SET(i, &mask);
    if (CPU_COUNT(&mask) < 2) return 77;
    assert(sched_setaffinity(0, sizeof mask, &mask) == 0);
    openblas_set_num_threads(2);
    assert(openblas_get_num_threads() == 2);
    check_affinity(&mask);

    /* A padded input also triggers scheduled copying on the portable backend. */
    enum { N = 520, LD = 521 };
    double *a = malloc(LD * N * sizeof *a), *b = malloc(N * N * sizeof *b);
    double *c = malloc(N * N * sizeof *c);
    assert(a && b && c);
    for (int i = 0; i < LD * N; ++i) a[i] = 1.;
    for (int i = 0; i < N * N; ++i) { b[i] = 2.; c[i] = 3.; }
    openblas_set_threads_callback_function(schedule);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1., a, LD, b, N, 1., c, N);
    assert(dispatches > 0);
    for (int i = 0; i < N * N; ++i) assert(c[i] == 2 * N + 3.);

    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) c[i + j * N] = i == j ? 4. : 0.;
    const bismuth_int n = N;
    bismuth_int info = -1;
    dpotrf_("L", &n, c, &n, &info);
    assert(info == 0);
    for (int i = 0; i < N; ++i) assert(c[i * (N + 1)] == 2.);
    const int before = dispatches;
    openblas_set_threads_callback_function(NULL);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1., a, LD, b, N, 0., c, N);
    assert(dispatches == before && c[N * N - 1] == 2 * N);
    free(a);
    free(b);
    free(c);
    assert(sched_setaffinity(0, sizeof host, &host) == 0);
}
