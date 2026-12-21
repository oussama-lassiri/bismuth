// FP64 one-lane teacher. All eight SoA vectors live only before the first
// correction; they occupy 8/64 of the idle solver pool for 16 RHS.
__global__ void extract(int h, const double *b, int lane, double *a) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < h)
        for (int j = 0; j < 24; ++j)
            a[j * h + s] = b[(24 * s + j) * 16 + lane];
}
__device__ double2 getz(const double *x, int i, int h) { return {x[i], x[i + h]}; }
__device__ double2 addz(double2 a, double2 b, double2 c) {
    return {a.x + b.x * c.x - b.y * c.y, a.y + b.x * c.y + b.y * c.x};
}
// Each thread owns both components of its complex number, even with y==a.
__global__ void ax(int h, double *y, const double *a, const double *b, double2 scale) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 12 * h)
        return;
    int i = j + (j / h) * h;
    double2 u = addz(getz(a, i, h), getz(b, i, h), scale);
    y[i] = u.x;
    y[i + h] = u.y;
}
__global__ void partial_dot(int h, const double *x, const double *y, double2 *sums) {
    __shared__ double2 buf[128];
    int t = threadIdx.x;
    double2 a{};
    for (int j = blockIdx.x * 128 + t; j < 12 * h; j += gridDim.x * 128) {
        int i = j + (j / h) * h;
        double2 z = getz(x, i, h);
        z.y = -z.y;
        a = addz(a, z, getz(y, i, h));
    }
    buf[t] = a;
    for (int k = 64; k; k /= 2) {
        __syncthreads();
        if (t < k) {
            buf[t].x += buf[t + k].x;
            buf[t].y += buf[t + k].y;
        }
    }
    if (!t)
        sums[blockIdx.x] = buf[0];
}

static bool learn(DiracGpuCtx *ctx, int lane) {
    auto st = ctx->stream;
    int h = ctx->half_vol, g = (h + 127) / 128, len = h * 24;
    auto b = reinterpret_cast<double *>(ctx->ws_pool);
    double *r = b + len, *p = r + len, *v = p + len, *t = v + len, *u = t + len, *x = u + len,
           *tmp = x + len;
    constexpr int blocks = 128;
    auto sums = reinterpret_cast<double2 *>(tmp + len);
    auto dot = [&](const double *a, const double *d) {
        double2 buf[blocks];
        partial_dot<<<blocks, 128, 0, st>>>(h, a, d, sums);
        gpu_ok(cudaMemcpyAsync(buf, sums, sizeof(buf), cudaMemcpyDeviceToHost, st));
        gpu_ok(cudaStreamSynchronize(st));
        Z sum{};
        for (auto z : buf)
            sum += Z(z.x, z.y);
        return sum;
    };
    auto update = [&](double *y, const double *a, const double *d, Z z) {
        ax<<<(12 * h + 255) / 256, 256, 0, st>>>(h, y, a, d, make_double2(z.real(), z.imag()));
    };
    auto apply = [&](const double *a, double *y) {
        for (int par = 1; par >= 0; --par)
            hop_fused_mrhs_k<double, Clover64, 1><<<g, 128, 0, st>>>(
                h, par, 0, ctx->d_links12_64, ctx->d_cl64_inv, ctx->d_fwd, ctx->d_bwd, ctx->d_twrap,
                par ? a : tmp, nullptr, par ? tmp : y, 1);
        update(y, a, y, -1.);
    };
    extract<<<g, 128, 0, st>>>(h, ctx->ws_bt64, lane, tmp);
    apply_cl_inv_t_k<double, Clover64, 1><<<g, 128, 0, st>>>(h, 1, ctx->d_cl64_inv, tmp, b);
    gpu_ok(cudaMemcpyAsync(r, b, len * 8, cudaMemcpyDeviceToDevice, st));
    gpu_ok(cudaMemsetAsync(x, 0, len * 8, st));
    double n2 = dot(b, b).real();
    if (!(n2 > 0 && std::isfinite(n2)))
        return false;
    List A, B, O;
    Z rho = 1., al = 1., om = 1.;
    auto valid = [](Z z) { return std::isfinite(std::abs(z)) && std::abs(z) > 1e-100; };
    for (int k = 0; k < 384; ++k) {
        Z rn = dot(b, r), beta = (rn / rho) * (al / om);
        if (!valid(rn) || !valid(beta))
            return false;
        rho = rn;
        if (!k)
            gpu_ok(cudaMemcpyAsync(p, r, len * 8, cudaMemcpyDeviceToDevice, st));
        else {
            update(p, p, v, -om);
            update(p, r, p, beta);
        }
        apply(p, v);
        Z den = dot(b, v);
        if (!valid(den))
            return false;
        al = rho / den;
        if (!valid(al))
            return false;
        update(u, r, v, -al);
        apply(u, t);
        double tt = dot(t, t).real();
        if (!(tt > 0 && std::isfinite(tt)))
            return false;
        om = dot(t, u) / tt;
        if (!valid(om))
            return false;
        update(x, x, p, al);
        update(x, x, u, om);
        update(r, u, t, -om);
        A.push_back(al);
        B.push_back(beta);
        O.push_back(om);
        double err = dot(r, r).real() / n2;
        if (!(err >= 0 && std::isfinite(err)))
            return false;
        if (err <= 9e-22) {
            apply(x, u);
            update(u, b, u, -1.);
            ctx->plan.residual = sqrt(dot(u, u).real() / n2);
            return ctx->plan.residual <= 3.1e-11 && replay_weights(A, B, O, ctx->plan.weights);
        }
    }
    return false;
}
