#ifndef BISMUTH_MESON_SCHED_H
#define BISMUTH_MESON_SCHED_H
// Dynamic cost-estimated work-stealing CPU+GPU scheduler for batched meson contractions.
// Optimal makespan rule: CPU steals job iff t_cpu_est <= 0.92 * (remaining + gpu_inflight) * t_gpu_est.
#include <atomic>
#include <chrono>
#include <cstddef>
#include <exception>
#include <functional>
#include <thread>

struct BismuthSchedStats { size_t gpu_jobs = 0, cpu_jobs = 0; double wall_ms = 0.0; };

inline BismuthSchedStats bismuth_schedule_cpu_gpu(
    size_t ntables, double t_gpu_ms_est, double t_cpu_ms_est,
    const std::function<void(size_t)> &run_gpu, const std::function<void(size_t)> &run_cpu) {
    using clk = std::chrono::steady_clock;
    std::atomic<size_t> next{0}, gpu_busy{0}, cpu_done{0}, gpu_done{0};
    auto to_us = [](double ms) { // NaN or negative counts as 0; the bound keeps the cast and the running mean in range
        double us = ms * 1e3;
        return !(us > 0.0) ? 0LL : us < 1e15 ? (long long)us : (long long)1e15;
    };
    std::atomic<long long> tg_us{to_us(t_gpu_ms_est)}, tc_us{to_us(t_cpu_ms_est)};
    std::atomic<bool> stop{false}; // set when run_gpu throws: the call fails, so the CPU starts no further table
    std::exception_ptr ex_cpu = nullptr, ex_gpu = nullptr;
    auto t0 = clk::now();
    std::thread cpu_th([&]() {
        try {
            while (!stop.load(std::memory_order_acquire)) {
                size_t cur = next.load(std::memory_order_acquire);
                if (cur >= ntables) break;
                size_t rem = ntables - cur, inflight = gpu_busy.load(std::memory_order_acquire);
                double tg = (double)tg_us.load(std::memory_order_relaxed), tc = (double)tc_us.load(std::memory_order_relaxed);
                if (tc > 0.92 * (double)(rem + inflight) * tg) break;
                size_t idx = next.fetch_add(1, std::memory_order_acq_rel);
                if (idx >= ntables) break;
                auto c0 = clk::now(); run_cpu(idx);
                long long dt = std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - c0).count();
                tc_us.store(((long long)tc + dt) / 2, std::memory_order_relaxed);
                cpu_done.fetch_add(1, std::memory_order_relaxed);
            }
        } catch (...) { ex_cpu = std::current_exception(); }
    });
    try {
        for (;;) {
            size_t idx = next.fetch_add(1, std::memory_order_acq_rel);
            if (idx >= ntables) break;
            gpu_busy.store(1, std::memory_order_release);
            auto g0 = clk::now(); run_gpu(idx);
            gpu_busy.store(0, std::memory_order_release);
            long long dt = std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - g0).count();
            tg_us.store((tg_us.load(std::memory_order_relaxed) + dt) / 2, std::memory_order_relaxed);
            gpu_done.fetch_add(1, std::memory_order_relaxed);
        }
    } catch (...) { stop.store(true, std::memory_order_release); gpu_busy.store(0, std::memory_order_release); ex_gpu = std::current_exception(); }
    cpu_th.join();
    if (ex_gpu) std::rethrow_exception(ex_gpu);
    if (ex_cpu) std::rethrow_exception(ex_cpu);
    double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    return {gpu_done.load(), cpu_done.load(), ms};
}
#endif
