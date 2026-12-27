#include "distill_series.h"

// Allocate after the solver and projection workspaces. Keep a margin for lazy CUDA/cuBLAS
// allocations. Only an explicit strip session may retain a basis.
static cudaError_t distill_alloc_basis(double **basis, size_t slice_bytes, size_t all_bytes,
                                       uint64_t limit, bool &cache_all) {
    size_t available, total;
    cudaError_t status = cudaMemGetInfo(&available, &total);
    if (status != cudaSuccess)
        return status;

    constexpr size_t reserve = 512ULL << 20;
    cache_all = false;
    if (all_bytes <= limit && available >= reserve && all_bytes <= available - reserve) {
        double *full = nullptr;
        status = cudaMalloc(&full, all_bytes);
        if (status == cudaSuccess) {
            *basis = full;
            cache_all = true;
            return cudaSuccess;
        }
        // Free memory can change between the query and allocation. Only recover from OOM.
        if (status != cudaErrorMemoryAllocation)
            return status;
        status = cudaGetLastError();
        if (status != cudaSuccess && status != cudaErrorMemoryAllocation)
            return status;
    }
    return cudaMalloc(basis, slice_bytes);
}

// D19c: tau[t_sink] = V(t_sink)^H D^{-1} V(t_src) for all t_sink, fully on the GPU
// (build_perambulator_slice semantics). h_v_all = [lt][(3*v3) x n_ev] C64 col-major; h_taus =
// [lt][(4*n_ev) x (4*n_ev)] C64 col-major (row sp_sink*n_ev + k_sink, col sp_src*n_ev + k_src). rc
// and out_* as dirac_gpu_solve_stream_f64.
static int distill_locked(DiracGpuCtx *ctx, int count, const int *starts, int n_ev, int batch_R,
                          int prec_mode, double tol, int max_iters, const double *h_v_all,
                          double *const *outputs, double *out_max_res, double *out_total_ms,
                          uint64_t limit, bool group, DistillStats *stats, int first = 0,
                          int columns = 0, double **resident = nullptr) {
    if (!columns)
        columns = 4 * n_ev;
    int v3 = ctx->lx * ctx->ly * ctx->lz, dim = 4 * n_ev, is_soa1 = (prec_mode == 2), rc = 0,
        rk = 0;
    cudaStream_t st = ctx->stream;
    size_t v_slice_d = (size_t)3 * v3 * n_ev * 2, v_slice_bytes = v_slice_d * 8,
           all_v_bytes = (size_t)ctx->lt * v_slice_bytes,
           proj_bytes = (size_t)n_ev * 4 * batch_R * 16;
    bool cache_all = false;
    size_t delivery = 1;
    double worst = 0.0, mr = 0.0, *d_v = nullptr, *d_proj = nullptr, *d_x_slice = nullptr,
           *h_proj = (double *)malloc(proj_bytes);
    if (!h_proj)
        return -2;
    const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0),
                          zero = make_cuDoubleComplex(0.0, 0.0);
    auto t0 = std::chrono::steady_clock::now();
    (void)cudaGetLastError(); // slice, series and strip all come through here
    CK_CLEAN(ensure_full_ws_locked(ctx, batch_R, prec_mode == 1 || prec_mode >= 3, false));
    if (!ctx->cublas && cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        ctx->cublas = nullptr;
        rc = -2;
        goto cleanup;
    }
    if (cublasSetStream(ctx->cublas, st) != CUBLAS_STATUS_SUCCESS ||
        (size_t)3 * v3 * 4 * batch_R * 16 > (size_t)ctx->half_vol * 24 * ctx->ws_R * 8 * 4) {
        rc = -2;
        goto cleanup;
    }
    d_x_slice = (double *)ctx->ws_pool; // ws_pool is idle once solve_full_dev_locked returns (it
                                        // ends with a stream sync); size checked above
    CK_CLEAN(cudaMalloc(&d_proj, proj_bytes));
    if (resident && *resident) {
        cache_all = true;
        d_v = *resident;
    } else {
        CK_CLEAN(distill_alloc_basis(&d_v, v_slice_bytes, all_v_bytes, limit, cache_all));
    }

    if (group && cache_all && proj_bytes <= (64ULL << 20) / ctx->lt) {
        size_t free_bytes, total;
        CK_CLEAN(cudaMemGetInfo(&free_bytes, &total));
        size_t bytes = proj_bytes * ctx->lt;
        if (free_bytes >= bytes + (512ULL << 20)) {
            double *host = (double *)malloc(bytes);
            if (host) {
                double *device = nullptr;
                cudaError_t status = cudaMalloc(&device, bytes);
                if (status == cudaSuccess) {
                    free(h_proj);
                    h_proj = host;
                    double *old = d_proj;
                    d_proj = device;
                    CK_CLEAN(cudaFree(old));
                    delivery = ctx->lt;
                } else {
                    free(host);
                    if (status != cudaErrorMemoryAllocation)
                        CK_CLEAN(status);
                    status = cudaGetLastError();
                    if (status != cudaErrorMemoryAllocation)
                        CK_CLEAN(status);
                }
            }
        }
    }
    if (cache_all && !(resident && *resident)) {
        CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all, all_v_bytes, cudaMemcpyHostToDevice, st));
        if (stats)
            stats->basis_bytes += all_v_bytes;
    }
    for (int i = 0; i < count; ++i) {
        int t_src = starts[i];
        double *h_taus = outputs[i];
        if (!cache_all && stats)
            ++stats->streamed_sources;
        for (int r0 = 0; r0 < columns; r0 += batch_R) {
            int b_cur = (columns - r0 < batch_R) ? columns - r0 : batch_R,
                grd = (v3 * b_cur + 255) / 256;
            size_t nb = (size_t)ctx->half_vol * 24 * b_cur * 8;
            CK_CLEAN(cudaMemsetAsync(ctx->ws_be64, 0, nb, st));
            CK_CLEAN(cudaMemsetAsync(ctx->ws_bo64, 0, nb, st));
            if (!cache_all)
                CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all + (size_t)t_src * v_slice_d, v_slice_bytes,
                                         cudaMemcpyHostToDevice, st)); // t_sink loop overwrote it
            if (!cache_all && stats)
                stats->basis_bytes += v_slice_bytes;
            distill_build_rhs_k<<<grd, 256, 0, st>>>(
                ctx->lx, ctx->ly, ctx->lz, t_src, n_ev, first + r0, b_cur, is_soa1, ctx->half_vol,
                d_v + (cache_all ? (size_t)t_src * v_slice_d : 0), ctx->ws_be64, ctx->ws_bo64);
            CK_CLEAN(cudaGetLastError());
            if ((rk = solve_full_dev_locked(ctx, b_cur, prec_mode, tol, max_iters, &mr, nullptr,
                                            nullptr, nullptr)) == -1 ||
                rk == -2) {
                rc = rk;
                goto cleanup;
            }
            worst = worst_of(worst, mr);
            rc = (rc == -3 || rk == -3) ? -3 : ((rc == 1 || rk == 1) ? 1 : 0);
            for (int t = 0; t < ctx->lt; ++t) {
                if (!cache_all)
                    CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all + (size_t)t * v_slice_d, v_slice_bytes,
                                             cudaMemcpyHostToDevice, st));
                if (!cache_all && stats)
                    stats->basis_bytes += v_slice_bytes;
                distill_gather_tslice_k<<<grd, 256, 0, st>>>(ctx->lx, ctx->ly, ctx->lz, t, b_cur,
                                                             is_soa1, ctx->half_vol, ctx->ws_xe64,
                                                             ctx->ws_xo64, d_x_slice);
                CK_CLEAN(cudaGetLastError()); // proj (n_ev x 4*b_cur) = V(t)^H x_slice
                size_t stride = (size_t)n_ev * 4 * b_cur;
                if (cublasZgemm(
                        ctx->cublas, CUBLAS_OP_C, CUBLAS_OP_N, n_ev, 4 * b_cur, 3 * v3, &one,
                        (const cuDoubleComplex *)(d_v + (cache_all ? (size_t)t * v_slice_d : 0)),
                        3 * v3, (const cuDoubleComplex *)d_x_slice, 3 * v3, &zero,
                        (cuDoubleComplex *)d_proj + (t % delivery) * stride,
                        n_ev) != CUBLAS_STATUS_SUCCESS) {
                    rc = -2;
                    goto cleanup;
                }

                if ((t + 1) % delivery != 0)
                    continue;
                auto before = stats ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
                size_t bytes = delivery * stride * 16;
                CK_CLEAN(cudaMemcpyAsync(h_proj, d_proj, bytes, cudaMemcpyDeviceToHost, st));
                CK_CLEAN(cudaStreamSynchronize(st));
                if (stats) {
                    stats->result_bytes += bytes;
                    ++stats->delivery_waits;
                    stats->delivery_ms += std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - before)
                                              .count();
                }
                // Projection column sp*b_cur+j -> tau column r0+j, rows sp*n_ev..+n_ev.
                for (size_t k = 0; k < delivery; ++k) {
                    size_t sink = t + 1 - delivery + k;
                    for (int sp = 0; sp < 4; ++sp) {
                        for (int j = 0; j < b_cur; ++j) {
                            size_t dst = sink * dim * columns + (size_t)(r0 + j) * dim + sp * n_ev;
                            size_t src = k * stride + (size_t)(sp * b_cur + j) * n_ev;
                            memcpy(h_taus + 2 * dst, h_proj + 2 * src, (size_t)n_ev * 16);
                        }
                    }
                }
            }
            if (stats && rc != 0)
                goto cleanup;
        }
    }
cleanup:
    if (cudaStreamSynchronize(st) != cudaSuccess)
        rc = -2; // no copy or GEMM outlives the call
    if (resident && cache_all) {
        *resident = rc ? nullptr : d_v;
        if (!rc)
            d_v = nullptr;
    }
    if (cudaFree(d_v) != cudaSuccess)
        rc = -2;
    if (cudaFree(d_proj) != cudaSuccess)
        rc = -2;
    free(h_proj);
    if (out_max_res)
        *out_max_res = worst;
    if (out_total_ms)
        *out_total_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
    return rc;
}

static bool distill_valid(DiracGpuCtx *ctx, int n, int batch, int precision, double tol,
                          int iters) {
    if (!ctx || n < 1 || n > INT32_MAX / 4 || !solve_args_ok(batch, precision, tol, iters))
        return false;
    size_t rows = 3ULL * ctx->lx * ctx->ly * ctx->lz;
    size_t dim = 4ULL * n;
    return rows >= (size_t)n && rows <= INT32_MAX && rows <= SIZE_MAX / 16 / n / ctx->lt &&
           dim <= SIZE_MAX / 16 / dim / ctx->lt && rows / 3 <= (INT32_MAX - 255) / batch;
}

int dirac_gpu_distill_slice(DiracGpuCtx *ctx, int start, int n, int batch, int precision,
                            double tol, int iters, const double *basis, double *output,
                            double *worst, double *ms) {
    if (!distill_valid(ctx, n, batch, precision, tol, iters) || !basis || !output || start < 0 ||
        start >= ctx->lt)
        return -1;
    if (!on_device(ctx))
        return BISMUTH_GPU_WRONG_DEVICE;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    return distill_locked(ctx, 1, &start, n, batch, precision, tol, iters, basis, &output, worst,
                          ms, UINT64_MAX, false, nullptr);
}

int dirac_gpu_distill_series(DiracGpuCtx *ctx, int count, const int *starts, int n, int batch,
                             int precision, double tol, int iters, const double *basis,
                             double *const *outputs, int policy, uint64_t limit,
                             DistillStats *stats) {
    if (!stats)
        return -1;
    *stats = {};
    if (!distill_valid(ctx, n, batch, precision, tol, iters) || !basis || !outputs || !starts ||
        count < 1 || policy < 0 || policy > 2)
        return -1;
    for (int i = 0; i < count; ++i) {
        if (starts[i] < 0 || starts[i] >= ctx->lt || !outputs[i])
            return -1;
    }
    if (!on_device(ctx))
        return BISMUTH_GPU_WRONG_DEVICE;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    int step = policy ? count : 1;
    for (int i = 0; i < count; i += step) {
        double worst = 0;
        int rc = distill_locked(ctx, step, starts + i, n, batch, precision, tol, iters, basis,
                                outputs + i, &worst, nullptr, limit, policy == 2, stats);
        stats->worst_residual = worst_of(stats->worst_residual, worst);
        if (rc)
            return rc;
    }
    return 0;
}

int dirac_gpu_distill_strip(DiracGpuCtx *ctx, double **resident, int start, int n, int first,
                            int columns, int width, double tol, int iters, const double *basis,
                            double *output, uint64_t limit, DistillStats *stats) {
    if (!ctx || !resident)
        return -1;
    std::lock_guard<std::mutex> lock(ctx->mtx);
    if (!columns) {
        if (!*resident)
            return 0;
        if (!on_device(ctx))
            return BISMUTH_GPU_WRONG_DEVICE;
        (void)cudaGetLastError();
        if (cudaFree(*resident) != cudaSuccess)
            return -2;
        *resident = nullptr;
        return 0;
    }
    if (!distill_valid(ctx, n, width, 4, tol, iters) || !stats || !basis || !output || first < 0 ||
        columns < 1 || columns > 4 * n - first || start < 0 || start >= ctx->lt)
        return -1;
    if (!on_device(ctx))
        return BISMUTH_GPU_WRONG_DEVICE;
    *stats = {};
    return distill_locked(ctx, 1, &start, n, width, 4, tol, iters, basis, &output,
                          &stats->worst_residual, nullptr, limit, true, stats, first, columns,
                          resident);
}
