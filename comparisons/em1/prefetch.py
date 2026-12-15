"""Build the opt-in lookahead comparison from the pinned grouped CUDA trial.
From comparisons/em1 run python3 prefetch.py <original dirac_gpu.cu> <new directory>.
No device is used or configured by this generator.
"""
from pathlib import Path
import subprocess
import sys


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected grouped source for {old!r}")
    return text.replace(old, new)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("use ordinary Python so the base generator checks its input hash")
    out = Path(sys.argv[2])
    subprocess.run([sys.executable, "group.py", sys.argv[1], str(out)], check=True)
    header = out / "schedule.hpp"
    plan = header.read_text()
    plan = replace(plan, "and use one replaceable slot.", "and alternate two replaceable slots if possible.")
    plan = replace(plan, "first unpinned slice is resident.", "replaceable slots are consumed before eviction.")
    plan = replace(plan, "int fixed() const { return slots == count ? count : slots - 1; }",
                   """bool overlap() const { return slots >= 3 && slots < count; }
    int fixed() const { return slots == count ? count : slots - (overlap() ? 2 : 1); }""")
    plan = replace(plan, "u<fixed() ? u : slots-1", "u<fixed() ? u : fixed() + (overlap() ? (u-fixed())%2 : 0)")
    plan = replace(plan, "i>fixed()", "i>=slots")
    header.write_text(plan)
    path = out / "dirac_gpu.cu"
    text = path.read_text()
    start = text.index("int dirac_gpu_distill_slice(")
    end = text.index("\n}", start)
    body = text[start:end]
    body = replace(body, "    int group_limit = 0;", """    int group_limit = 0;
    cudaStream_t uploads = nullptr;
    cudaEvent_t reusable = nullptr, ready = nullptr;""")
    body = replace(body, "    for (int r0 = 0;", """    // Check after the grouped trial's allocation fallback to one slot.
    if (plan.overlap()) {
        CK_CLEAN(cudaStreamCreateWithFlags(&uploads, cudaStreamNonBlocking));
        CK_CLEAN(cudaEventCreateWithFlags(&reusable, cudaEventDisableTiming));
        CK_CLEAN(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    }
    for (int r0 = 0;""")
    old = "            if (plan.sink_copy(i,batch)) CK_CLEAN(cudaMemcpyAsync(slot, h_v_all + (size_t)t * v_slice_d, v_slice_bytes, cudaMemcpyHostToDevice, st));"
    body = replace(body, old, """            if (uploads) {
                // A wait binds the last record at submission. Submit the current
                // wait before recording the next copy into the same event.
                if (plan.sink_copy(i,batch)) CK_CLEAN(cudaStreamWaitEvent(st, ready, 0));
                if (i+1 < ctx->lt && plan.sink_copy(i+1,batch)) {
                    int next = plan.sink(i+1,batch);
                    double *target = d_v + (size_t)plan.position(next)*v_slice_d;
                    // Current sink and next write never alias. The next slot
                    // may have been used by any earlier GEMM on st.
                    CK_CLEAN(cudaEventRecord(reusable, st));
                    CK_CLEAN(cudaStreamWaitEvent(uploads, reusable, 0));
                    CK_CLEAN(cudaMemcpyAsync(target, h_v_all + (size_t)next*v_slice_d,
                                              v_slice_bytes, cudaMemcpyHostToDevice, uploads));
                    CK_CLEAN(cudaEventRecord(ready, uploads));
                }
            } else if (plan.sink_copy(i,batch)) {
                CK_CLEAN(cudaMemcpyAsync(slot, h_v_all + (size_t)t*v_slice_d,
                                          v_slice_bytes, cudaMemcpyHostToDevice, st));
            }""")
    body = replace(body, "    cudaFree(d_v);", """    // Drain queued uploads even if a gather, copy or GEMM failed.
    if (uploads && cudaStreamSynchronize(uploads) != cudaSuccess) rc = -2;
    if (ready && cudaEventDestroy(ready) != cudaSuccess) rc = -2;
    if (reusable && cudaEventDestroy(reusable) != cudaSuccess) rc = -2;
    if (uploads && cudaStreamDestroy(uploads) != cudaSuccess) rc = -2;
    cudaFree(d_v);""")
    path.write_text(text[:start] + body + text[end:])
