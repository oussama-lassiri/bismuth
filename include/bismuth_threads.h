#ifndef BISMUTH_THREADS_H
#define BISMUTH_THREADS_H

#include <stddef.h>
#if defined(__linux__) && !defined(__ANDROID__) && defined(_GNU_SOURCE)
#include <sched.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*openblas_dojob_callback)(int thread_num, void *jobdata, int dojob_data);
typedef void (*openblas_threads_callback)(int sync, openblas_dojob_callback dojob, int numjobs,
                                          size_t jobdata_elsize, void *jobdata, int dojob_data);
/* Replaces native dispatch for parallel jobs; NULL restores it. Bismuth passes
 * sync=1. The scheduler calls dojob on each opaque element at
 * (char *)jobdata + i * jobdata_elsize, passing through dojob_data, and waits
 * for all calls to finish before returning. Do not modify or retain the job
 * storage, unwind, or leave the callback via longjmp.
 * The scheduler may be called concurrently. Replacement does not wait for
 * active calls, so keep the previous scheduler loaded until they finish. */
void openblas_set_threads_callback_function(openblas_threads_callback callback);

#if defined(__linux__) && !defined(__ANDROID__) && defined(_GNU_SOURCE)
/* Requires _GNU_SOURCE before including any system headers. The final index
 * (openblas_get_num_threads() - 1) refers to the caller; earlier indices
 * refer to native workers, not to an installed scheduler's threads. */
int openblas_setaffinity(int thread_idx, size_t cpusetsize, cpu_set_t *cpu_set);
int openblas_getaffinity(int thread_idx, size_t cpusetsize, cpu_set_t *cpu_set);
#endif

/* Enables cancellation of subsequent ordinary CBLAS and Fortran GEMM calls on
 * the issuing thread. The token is valid until that thread exits. Read the
 * active generation atomically, then submit it with the token to cancel only
 * that generation. Coordinate with thread exit and discard cancelled results. */
size_t *openblas_cancel_token(void);
void openblas_cancel(size_t *token, size_t generation);

#ifdef __cplusplus
}
#endif

#endif
