#ifndef BISMUTH_ABI_FULL_H
#define BISMUTH_ABI_FULL_H

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "lapacke.h"

enum { CAP = 2200 };
#define SENTINEL 1234567.25

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, mode, #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define NEAR(actual, expected) CHECK(cabs((double complex)((actual) - (expected))) < 1e-10)

static inline int index_at(int layout, int ld, int row, int col)
{
    return layout == LAPACK_ROW_MAJOR ? row * ld + col : row + col * ld;
}

static inline int is_padding(int layout, int ld, int rows, int cols, int i)
{
    if (layout == LAPACK_ROW_MAJOR)
        return i / ld >= rows || i % ld >= cols;
    return i / ld >= cols || i % ld >= rows;
}

#define FILL(buffer) do { \
    for (int i = 0; i < CAP; ++i) (buffer)[i] = SENTINEL; \
} while (0)

#define PADDING(buffer, ld, rows, cols) do { \
    for (int i = 0; i < CAP; ++i) \
        if (is_padding(layout, (ld), (rows), (cols), i)) \
            CHECK((buffer)[i] == SENTINEL); \
} while (0)

#define MODES(run) do { \
    run("Fortran column-major", LAPACK_COL_MAJOR, 1); \
    run("LAPACKE column-major", LAPACK_COL_MAJOR, 0); \
    run("LAPACKE row-major", LAPACK_ROW_MAJOR, 0); \
} while (0)

#endif
