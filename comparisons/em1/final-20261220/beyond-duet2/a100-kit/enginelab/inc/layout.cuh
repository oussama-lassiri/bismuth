// Exercise the actual kernels on both parities with a distinct value in every slot.
extern "C" void roundtrip(DiracGpuCtx *ctx, double *a, double *b) {
    std::lock_guard<std::mutex> guard(ctx->mtx);
    int h = ctx->half_vol * 24;
    size_t n = size_t(h) * 32;
    for (size_t i = 0; i < n; ++i)
        a[i] = double(i + 1);
    auto temp = reinterpret_cast<double *>(ctx->ws_pool);
    dim3 grid(h / 32, 2), block(32, 8);
    gpu_ok(cudaMemcpy(temp, a, n * 8, cudaMemcpyHostToDevice));
    rearrange<true><<<grid, block>>>(temp, ctx->ws_be64, ctx->ws_bo64, h);
    gpu_ok(cudaGetLastError());
    gpu_ok(cudaMemcpy(b, ctx->ws_be64, n * 4, cudaMemcpyDeviceToHost));
    gpu_ok(cudaMemcpy(b + n / 2, ctx->ws_bo64, n * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i)
        if (b[i] != a[(i % 16) * 2 * h + i / 16])
            abort();
    rearrange<false><<<grid, block>>>(temp, ctx->ws_be64, ctx->ws_bo64, h);
    gpu_ok(cudaGetLastError());
    gpu_ok(cudaMemcpy(b, temp, n * 8, cudaMemcpyDeviceToHost));
    if (memcmp(a, b, n * 8))
        abort();
}

// Unranked audit: return a copy of the exact 16 solved spinors to the CPU checker.
extern "C" void read_solution(DiracGpuCtx *ctx, double *out) {
    std::lock_guard<std::mutex> guard(ctx->mtx);
    int h = ctx->half_vol * 24;
    auto scratch = reinterpret_cast<double *>(ctx->ws_pool);
    rearrange<false><<<dim3(h / 32, 2), dim3(32, 8)>>>(scratch, ctx->ws_xe64, ctx->ws_xo64, h);
    gpu_ok(cudaGetLastError());
    gpu_ok(cudaMemcpy(out, scratch, size_t(h) * 32 * 8, cudaMemcpyDeviceToHost));
}
