#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
struct DiracGpuCtx;
struct DistillStats {
    uint64_t basis_bytes, result_bytes, delivery_waits, streamed_sources;
    double delivery_ms, worst_residual;
};

// Single immutable basis, never retained across calls. Starts[count] and outputs[count]
// in caller order. Each distinct writable output holds lt*(4*nev)^2 complex doubles,
// with the same layout as dirac_gpu_distill_slice. Discard ALL outputs on nonzero rc.
// policy 0: observe independent calls; 1: share basis; 2: also group deliveries.
// max_basis_bytes limits optional residency (0 forces streaming; one slice is mandatory).
// delivery_ms includes the host copy call and waiting for preceding stream work.
int dirac_gpu_distill_series(struct DiracGpuCtx *ctx, int count, const int *starts, int nev,
                             int batch, int precision, double tolerance, int iterations,
                             const double *basis, double *const *outputs, int policy,
                             uint64_t max_basis_bytes, struct DistillStats *stats);
#ifdef __cplusplus
}
#endif
