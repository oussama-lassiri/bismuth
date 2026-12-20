// Single synchronous caller in the diagnostic executable only. No stream sync per event.
struct Timings {
    static constexpr int limit = 12288;
    cudaEvent_t ev[limit];
    int kind[limit / 2], count = 0;
    void init() {
        for (auto &e : ev)
            gpu_ok(cudaEventCreate(&e));
    }
    void begin(int group, cudaStream_t stream) {
        if (count >= limit)
            abort();
        kind[count / 2] = group;
        gpu_ok(cudaEventRecord(ev[count++], stream));
    }
    void end(cudaStream_t stream) { gpu_ok(cudaEventRecord(ev[count++], stream)); }
    void read(double *out) {
        for (int i = 0; i < count; i += 2) {
            float ms;
            gpu_ok(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
            out[kind[i / 2]] += ms;
        }
        count = 0;
    }
    void release() {
        for (auto e : ev)
            gpu_ok(cudaEventDestroy(e));
    }
};
static Timings trace;
