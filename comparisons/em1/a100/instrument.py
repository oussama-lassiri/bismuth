"""Produce a private diagnostics-only copy. Fail on any ambiguous source anchor."""
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()


def replace(needle, value):
    global source
    if source.count(needle) != 1:
        raise ValueError(needle)
    source = source.replace(needle, value)


def before(needle, code):
    replace(needle, code + '\n' + needle)


before('extern "C" {', """
// Exactly one synchronous benchmark caller; no concurrent streams or other entry points.
static cudaEvent_t stamps[7];
static int switches;
static double enqueue[2];
static std::chrono::steady_clock::time_point copy_start;
static void mark(cudaStream_t s, int i) {
    if (cudaEventRecord(stamps[i], s) != cudaSuccess) std::abort();
}
static double elapsed_copy() {
    return std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now() - copy_start).count();
}
extern "C" void timer_init() {
    for (auto &e : stamps) if (cudaEventCreate(&e) != cudaSuccess) std::abort();
}
extern "C" int timer_get(double *times) {
    for (int i=0; i<6; ++i) {
        float t;
        if (cudaEventElapsedTime(&t, stamps[i], stamps[i+1]) != cudaSuccess) std::abort();
        times[i] = t;
    }
    times[6] = enqueue[0];
    times[7] = enqueue[1];
    return switches;
}
extern "C" void timer_free() {
    for (auto &e : stamps) if (cudaEventDestroy(e) != cudaSuccess) std::abort();
}
""")
replace('prev_max_rel) cur_prec = 0;', 'prev_max_rel) { ++switches; cur_prec = 0; }')
before('    CK_CLEAN(cudaMemcpyAsync(ctx->ws_be64, h_be64, nb,',
       '    switches = 0; mark(ctx->stream,0); copy_start = std::chrono::steady_clock::now();')
before('    rc = solve_full_dev_locked(ctx, R, prec_mode, tol, max_iters, out_max_res,',
       '    enqueue[0] = elapsed_copy(); mark(ctx->stream,1);')
before('        int lm = 0; if ((rc = solve_schur_dev_locked', '        mark(st,2);')
before('        if (out_matvecs) *out_matvecs = lm;', '        mark(st,3);')
before('        hop(0, 4, ctx->d_cl64, ctx->ws_xo64,', '        mark(st,4);')
before('    if (rc == 0 || rc == 1 || rc == -3) { CK_CLEAN(cudaMemcpyAsync(h_xe64,',
       '    mark(ctx->stream,5); copy_start = std::chrono::steady_clock::now();')
before('cleanup: return (cudaStreamSynchronize(ctx->stream) != cudaSuccess) ? -2 : rc; // no copy',
       '    enqueue[1] = elapsed_copy(); mark(ctx->stream,6);')
Path(sys.argv[2]).write_text(source)
