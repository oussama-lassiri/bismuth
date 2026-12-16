#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>

int main() {
    // Em1 48x24^3 R=16 half-spinor f64 = 331776 * 24 * 16 * 8 = 1.019 GB; full = 2.038 GB
    size_t half_bytes = (size_t)331776 * 24 * 16 * 8;
    size_t ws_bytes = (size_t)8660ULL * 1024 * 1024;
    auto now = [](){ return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b){ return std::chrono::duration<double, std::milli>(b - a).count(); };

    // 1. cudaMalloc/cudaFree 8.66 GiB latency
    void *d_ws = nullptr;
    auto t0 = now();
    cudaMalloc(&d_ws, ws_bytes);
    cudaDeviceSynchronize();
    auto t1 = now();
    cudaFree(d_ws);
    cudaDeviceSynchronize();
    auto t2 = now();
    printf("cudaMalloc(8.66GiB)=%.2f ms | cudaFree=%.2f ms | total=%.2f ms (%.2f ms/RHS)\n",
           ms(t0,t1), ms(t1,t2), ms(t0,t2), ms(t0,t2)/16.0);

    // 2. Pageable vs Pinned H2D & D2H for 1.02 GB (half) and 2.04 GB (full)
    void *d_buf = nullptr; cudaMalloc(&d_buf, half_bytes);
    void *h_page = malloc(half_bytes); memset(h_page, 1, half_bytes);
    void *h_pin = nullptr; cudaHostAlloc(&h_pin, half_bytes, cudaHostAllocDefault); memset(h_pin, 1, half_bytes);

    t0 = now(); cudaMemcpy(d_buf, h_page, half_bytes, cudaMemcpyHostToDevice); t1 = now();
    cudaMemcpy(h_page, d_buf, half_bytes, cudaMemcpyDeviceToHost); t2 = now();
    printf("Pageable 1.02GB: H2D=%.2f ms (%.1f GB/s) | D2H=%.2f ms (%.1f GB/s) | sum=%.2f ms (%.2f ms/RHS)\n",
           ms(t0,t1), half_bytes/(ms(t0,t1)*1e6), ms(t1,t2), half_bytes/(ms(t1,t2)*1e6), ms(t0,t2), ms(t0,t2)/16.0);

    t0 = now(); cudaMemcpy(d_buf, h_pin, half_bytes, cudaMemcpyHostToDevice); t1 = now();
    cudaMemcpy(h_pin, d_buf, half_bytes, cudaMemcpyDeviceToHost); t2 = now();
    printf("Pinned   1.02GB: H2D=%.2f ms (%.1f GB/s) | D2H=%.2f ms (%.1f GB/s) | sum=%.2f ms (%.2f ms/RHS)\n",
           ms(t0,t1), half_bytes/(ms(t0,t1)*1e6), ms(t1,t2), half_bytes/(ms(t1,t2)*1e6), ms(t0,t2), ms(t0,t2)/16.0);

    cudaFreeHost(h_pin); free(h_page); cudaFree(d_buf);
    return 0;
}
