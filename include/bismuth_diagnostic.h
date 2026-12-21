#ifndef BISMUTH_DIAGNOSTIC_H
#define BISMUTH_DIAGNOSTIC_H

#include <stddef.h>
#include "bismuth_int.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef OPENBLAS_XERBLA_HANDLER_DEFINED
#define OPENBLAS_XERBLA_HANDLER_DEFINED
typedef void (*openblas_xerbla_handler)(const char *name, const bismuth_int *info,
                                        size_t name_length);
#endif

/* Returns the previous handler. NULL resets the default. Callbacks can run
 * concurrently, and their pointers are valid only until the callback returns.
 * The name need not be NUL-terminated. Replacement does not wait for callbacks
 * already in flight. */
openblas_xerbla_handler openblas_set_xerbla(openblas_xerbla_handler handler);
int xerbla_(char *name, bismuth_int *info, bismuth_int name_length);

/* Explicit diagnostic: prints to stderr and exits, independent of the handler. */
void cblas_xerbla(bismuth_int p, const char *routine, const char *format, ...);

#ifdef __cplusplus
}
#endif

#endif
