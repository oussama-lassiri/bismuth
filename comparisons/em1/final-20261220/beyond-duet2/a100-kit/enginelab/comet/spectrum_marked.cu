// The Spectrum projection, source unchanged, plus one line in the log when this library is the one loaded.
#include "spectrum.cu"
__attribute__((constructor)) static void spectrum_loaded() { fprintf(stderr, "PROJECTION spectrum\n"); }
