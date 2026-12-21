#ifndef BISMUTH_INT_H
#define BISMUTH_INT_H
#include <stdint.h>
/* Define BISMUTH_ILP64 only when linking the incompatible ILP64 build. */
#ifdef BISMUTH_ILP64
typedef int64_t bismuth_int;
#else
typedef int bismuth_int;
#endif
#endif
