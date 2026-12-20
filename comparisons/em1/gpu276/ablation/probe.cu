#include "device.cu"

extern "C" void configure(DiracGpuCtx *ctx, int lane, int cap) {
    replay_boundary(ctx,true);
    ctx->plan.gmres=lane==-2;
    ctx->plan.forced=lane==-2 ? 0 : lane;
    ctx->plan.cap=cap;
    ctx->plan.trace.reserve(65);
}

// Called synchronously after batch, never in the measured interval.
extern "C" void dump_groups(DiracGpuCtx *ctx) {
    auto &p=ctx->plan;
    auto values=[](const double *v) {
        for (int j=0;j<16;++j) printf("%s%.17g",j?",":"",v[j]);
    };
    printf("PLAN %d %d %zu %.17g %.17g %d [",p.lane,p.iterations,p.weights.size(),
           p.residual,p.train_ms,p.tiles);
    values(p.norms);
    puts("]");
    for (auto &g:p.trace) {
        printf("GROUP %d %d [",g.offset,g.count);
        values(g.rel);
        puts("]");
    }
    p.trace.clear();
    fflush(stdout);
}
