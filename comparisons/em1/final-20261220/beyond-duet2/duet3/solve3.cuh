// Duet3 solver: Duet2's corrections with the lean half-step of lean.cuh. Same tables, same FP64 defects, same exit rule.
// Each correction runs in one unit per lane, taken from its right-hand side.
static float *lean_peak = nullptr;
// 0 solved, 1 not converged, -3 unsuitable input (caller falls back)
static int solve3(DiracGpuCtx *g, Policy2 p, double tol, int limit, double *worst, int *mv, int *cycles, double *inner) {
    int h = g->half_vol, grid = int((size_t(h)*16 + 127)/128);
    auto st = g->stream;
    Full2 G{h, g->d_links12_64, g->d_cl64, g->d_cl64_inv, g->d_cl_inv, g->d_twrap};
    Hop2 even{tab.L, tab.C, tab.N}, odd{tab.L + 18*size_t(h), tab.C + 9*size_t(h), tab.N + 3*size_t(h)};
    auto S = reinterpret_cast<float4 *>(g->ws_hx), T = reinterpret_cast<float4 *>(g->ws_ht);
    if (!lean_peak) gpu_ok(cudaMalloc(&lean_peak, (size_t(grid) + 8)*16*sizeof(float)));
    const double top3 = getenv("DUET3_TOP") ? atof(getenv("DUET3_TOP")) : 16.;
    double *f = g->ws_bt64, *xe = g->ws_xe64, *xo = g->ws_xo64, bn[16], rn[16];
    auto total = [&](double out[16]) {
        fold_parts<<<8, 128, 0, st>>>(grid, tab.parts, tab.parts + size_t(grid)*16);
        gpu_ok(cudaGetLastError());
        gpu_ok(cudaMemcpyAsync(tab.host, tab.parts + size_t(grid)*16, 8*16*8, cudaMemcpyDeviceToHost, st));
        gpu_ok(cudaStreamSynchronize(st));
        for (int r = 0; r < 16; ++r) { out[r] = 0; for (int i = 0; i < 8; ++i) out[r] += tab.host[16*i + r]; }
    };
    auto t0 = std::chrono::steady_clock::now();
    const double stop = .9*tol;
    Lap lap{st};
    lap.at(-1);
    *mv = *cycles = 0;
    start2<<<grid, 128, 0, st>>>(G, g->ws_be64, g->ws_bo64, f, tab.parts);
    total(bn);
    for (double v : bn) if (!(v > 1e-200 && v < 1e200)) return -3;
    full2<EVEN_R0><<<grid, 128, 0, st>>>(G, tab.N, f, g->ws_be64, nullptr, nullptr, tab.B, tab.Bs, tab.parts);
    total(rn);
    lap.at(P_START);
    double last = INFINITY;
    for (;;) {
        double rel = 0;
        for (int r = 0; r < 16; ++r) { double v = sqrt(rn[r]/bn[r]); if (!std::isfinite(v)) return -3; rel = fmax(rel, v); }
        ++*cycles;
        if (*cycles > 1 && rel <= stop) break;
        if (rel >= last || *cycles > 20) return 1; // a short last correction may gain little; no gain at all is a stall
        last = rel;
        int pairs = std::max(1, std::min(p.cap, int(ceil(log(rel/stop)/p.rate + p.margin)))), hops = 2*pairs - 1;
        if (*mv + hops > limit) return 1;
#ifdef DUET_PILOT
        fprintf(stderr, "DUET3 cycle=%d worst=%.6g a=%.4g pairs=%d\n", *cycles, rel, p.a, pairs);
#endif
        float a = float(p.a);
        // One unit per lane: the largest component of the right-hand side becomes top3.
        peak3<<<grid, 128, 0, st>>>(h, tab.Bs, lean_peak);
        fold3<<<8, 128, 0, st>>>(grid, lean_peak, lean_peak + size_t(grid)*16);
        gpu_ok(cudaGetLastError());
        float peaks[8*16];
        gpu_ok(cudaMemcpyAsync(peaks, lean_peak + size_t(grid)*16, sizeof peaks, cudaMemcpyDeviceToHost, st));
        gpu_ok(cudaStreamSynchronize(st));
        Unit3 unit, inv;
        for (int r = 0; r < 16; ++r) {
            float pk = 0;
            for (int i = 0; i < 8; ++i) pk = fmaxf(pk, peaks[16*i + r]);
            if (!(pk > 0) || !std::isfinite(pk)) return -3;
            unit.u[r] = float(16384.*pk/top3); inv.u[r] = float(top3/(16384.*pk));
        }
        // S = b, then pairs-1 times S = b + K(aKS + (1-a)S), then x += (1 + aK)S, all in the lane unit.
        rescale3<<<grid, 128, 0, st>>>(h, tab.B, tab.Bs, inv, S, tab.B);
        for (int i = 0; i < hops - 1; ++i) {
            hop3<PLAIN, false><<<grid, 128, 0, st>>>(h, odd, S, T, nullptr, a);
            if (i&1) hop3<PLUS, false><<<grid, 128, 0, st>>>(h, even, T, S, tab.B, a);
            else hop3<MIX, false><<<grid, 128, 0, st>>>(h, even, T, S, nullptr, a);
        }
        lap.at(P_HOP);
        hop3<PLAIN, false><<<grid, 128, 0, st>>>(h, odd, S, T, nullptr, a);
        if (*cycles == 1) last3<true><<<grid, 128, 0, st>>>(h, even, T, S, xe, a, unit);
        else last3<false><<<grid, 128, 0, st>>>(h, even, T, S, xe, a, unit);
        *mv += hops;
        lap.at(P_LAST);
        full2<ODD_X><<<grid, 128, 0, st>>>(G, tab.N + 3*size_t(h), xe, f, nullptr, xo, nullptr, nullptr, nullptr);
        full2<EVEN_R><<<grid, 128, 0, st>>>(G, tab.N, xo, g->ws_be64, xe, nullptr, tab.B, tab.Bs, tab.parts);
        total(rn);
        lap.at(P_DEFECT);
    }
    double ro[16];
    full2<ODD_R><<<grid, 128, 0, st>>>(G, tab.N + 3*size_t(h), xe, g->ws_bo64, xo, nullptr, nullptr, nullptr, tab.parts);
    total(ro);
    lap.at(P_FINAL);
    *worst = 0;
    for (int r = 0; r < 16; ++r) *worst = worst_of(*worst, sqrt((rn[r] + ro[r])/bn[r]));
    *inner = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#ifdef DUET_PROFILE
    printf("PROFILE3 {\"start\":%.4f,\"hops\":%.4f,\"last\":%.4f,\"defect\":%.4f,\"final\":%.4f,\"mv\":%d,\"cycles\":%d}\n",
           lap.sum[0], lap.sum[1], lap.sum[2], lap.sum[3], lap.sum[4], *mv, *cycles - 1);
#endif
    return *worst <= tol ? 0 : 1;
}
