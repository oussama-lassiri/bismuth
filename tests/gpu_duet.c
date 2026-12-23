/* On-request test of dirac_gpu_solve_duet_f64 against dirac_gpu_solve_full_f64 and against the operator written out on
   the CPU. scripts/build_gpu.sh compiles it; with --run it uses the GPU. */
#include <complex.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime_api.h>
#include "bismuth_gpu.h"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define TOL 1e-10

typedef struct {
    int half;
    float *l32; double *l64; struct Clover32 *c32, *i32; struct Clover64 *c64, *i64; int *fwd, *bwd; uint8_t *wrap;
    struct DiracGpuCtx *ctx;
} Field;

static double draw(uint64_t *s) { *s = *s * 6364136223846793005u + 1442695040888963407u; return (double)(*s >> 11) * 0x1p-53; }
static double complex disc(uint64_t *s) { double x = draw(s) - 0.5, y = draw(s) - 0.5; return x + y * I; }

/* Two rows of a random SU(3) matrix. */
static void su3_rows(uint64_t *s, double *out) {
    double complex v[2][3];
    for (int i = 0; i < 2; ++i) {
        double n = 0.0;
        for (int c = 0; c < 3; ++c) v[i][c] = disc(s);
        if (i) { double complex p = 0; for (int c = 0; c < 3; ++c) p += conj(v[0][c]) * v[1][c]; for (int c = 0; c < 3; ++c) v[1][c] -= p * v[0][c]; }
        for (int c = 0; c < 3; ++c) n += creal(v[i][c] * conj(v[i][c]));
        for (int c = 0; c < 3; ++c) { v[i][c] /= sqrt(n); out[(i * 3 + c) * 2] = creal(v[i][c]); out[(i * 3 + c) * 2 + 1] = cimag(v[i][c]); }
    }
}

static void invert6(double complex a[6][6], double complex inv[6][6]) { /* Gauss-Jordan; a is Hermitian positive */
    for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) inv[i][j] = i == j;
    for (int c = 0; c < 6; ++c) {
        double complex p = 1.0 / a[c][c];
        for (int j = 0; j < 6; ++j) { a[c][j] *= p; inv[c][j] *= p; }
        for (int r = 0; r < 6; ++r) if (r != c) {
            double complex f = a[r][c];
            for (int j = 0; j < 6; ++j) { a[r][j] -= f * a[c][j]; inv[r][j] -= f * inv[c][j]; }
        }
    }
}

/* Antiperiodic in time, sites even first with s = lexicographic index / 2 (x fastest). The clover blocks are mass plus a
   random Hermitian part of size `rough`; the same seed gives the same links. */
static Field field(int lt, int lx, int ly, int lz, double mass, double rough, uint64_t seed, int no_hops) {
    Field f;
    int vol = lt * lx * ly * lz;
    f.half = vol / 2;
    f.l32 = malloc(vol * 48 * sizeof *f.l32); f.l64 = malloc(vol * 48 * sizeof *f.l64);
    f.c32 = malloc(vol * sizeof *f.c32); f.i32 = malloc(vol * sizeof *f.i32);
    f.c64 = malloc(vol * sizeof *f.c64); f.i64 = malloc(vol * sizeof *f.i64);
    f.fwd = malloc(vol * 4 * sizeof *f.fwd); f.bwd = malloc(vol * 4 * sizeof *f.bwd); f.wrap = malloc(vol);
    const int dim[4] = {lt, lx, ly, lz}, stride[4] = {lx * ly * lz, 1, lx, lx * ly};
    uint64_t links = seed, clover = seed + 1;
    for (int i = 0; i < vol; ++i) {
        int t = i / stride[0], x = i % lx, y = i / lx % ly, z = i / (lx * ly) % lz, id = ((t + x + y + z) & 1) * f.half + i / 2;
        f.wrap[id] = no_hops ? 4 : (uint8_t)((t == lt - 1 ? 1 : 0) | (t == 0 ? 2 : 0));
        for (int mu = 0; mu < 4; ++mu) {
            int k = i / stride[mu] % dim[mu];
            f.fwd[id * 4 + mu] = (i + ((k + 1) % dim[mu] - k) * stride[mu]) / 2;
            f.bwd[id * 4 + mu] = (i + ((k + dim[mu] - 1) % dim[mu] - k) * stride[mu]) / 2;
            su3_rows(&links, f.l64 + (id * 4 + mu) * 12);
            for (int j = 0; j < 12; ++j) f.l32[(id * 4 + mu) * 12 + j] = (float)f.l64[(id * 4 + mu) * 12 + j];
        }
        for (int h = 0; h < 2; ++h) {
            double complex a[6][6], inv[6][6];
            for (int r = 0; r < 6; ++r) {
                a[r][r] = mass + rough * (draw(&clover) - 0.5);
                for (int c = r + 1; c < 6; ++c) { a[r][c] = rough * disc(&clover); a[c][r] = conj(a[r][c]); }
            }
            double complex copy[6][6];
            memcpy(copy, a, sizeof a);
            invert6(copy, inv);
            for (int r = 0, n = 0; r < 6; ++r) {
                f.c64[id].d[h][r] = creal(a[r][r]); f.i64[id].d[h][r] = creal(inv[r][r]);
                f.c32[id].d[h][r] = (float)creal(a[r][r]); f.i32[id].d[h][r] = (float)creal(inv[r][r]);
                for (int c = r + 1; c < 6; ++c, ++n) {
                    f.c64[id].u[h][n][0] = creal(a[r][c]); f.c64[id].u[h][n][1] = cimag(a[r][c]);
                    f.i64[id].u[h][n][0] = creal(inv[r][c]); f.i64[id].u[h][n][1] = cimag(inv[r][c]);
                    for (int p = 0; p < 2; ++p) { f.c32[id].u[h][n][p] = (float)f.c64[id].u[h][n][p]; f.i32[id].u[h][n][p] = (float)f.i64[id].u[h][n][p]; }
                }
            }
        }
    }
    f.ctx = dirac_gpu_create(lt, lx, ly, lz, f.l32, f.c32, f.i32, f.l64, f.c64, f.i64, f.fwd, f.bwd, f.wrap);
    CHECK(f.ctx != NULL);
    if (!f.ctx) exit(1);
    return f;
}

static void drop(Field *f) {
    dirac_gpu_destroy(f->ctx);
    free(f->l32); free(f->l64); free(f->c32); free(f->i32); free(f->c64); free(f->i64); free(f->fwd); free(f->bwd); free(f->wrap);
}

/* A block of R right-hand sides and its two answers: [half][24][R], even then odd. */
typedef struct { int R; size_t n; double *b, *x, *old; } Block;
static Block block(const Field *f, int R) {
    Block k = {R, (size_t)f->half * 24 * R, NULL, NULL, NULL};
    k.b = malloc(2 * k.n * sizeof(double)); k.x = malloc(2 * k.n * sizeof(double)); k.old = malloc(2 * k.n * sizeof(double));
    for (size_t i = 0; i < 2 * k.n; ++i) k.b[i] = sin((double)i + 1.0);
    return k;
}
static void done(Block *k) { free(k->b); free(k->x); free(k->old); }
static void scale_lane(Block *k, int r, double by) { for (size_t i = r; i < 2 * k->n; i += k->R) k->b[i] *= by; }

/* The larger one, and NaN if there is one, which fmax would hide. */
static double worse(double a, double b) { return isnan(a) || b <= a ? a : b; }
/* Largest entry and 2-norm of lane r of v after division by `unit`. */
static double top(const Block *k, const double *v, int r) { double m = 0.0; for (size_t i = r; i < 2 * k->n; i += k->R) m = worse(m, fabs(v[i])); return m; }
static double norm(const Block *k, const double *v, const double *w, int r, double unit) {
    double s = 0.0;
    for (size_t i = r; i < 2 * k->n; i += k->R) s = hypot(s, v[i] / unit - (w ? w[i] / unit : 0.0));
    return s;
}

/* Largest ||b - D x|| / ||b|| over the lanes, with the hop written out from the projection tables of the kernels.
   Infinity for an answer other than zero to a zero right-hand side. */
static double cpu_residual(const Field *f, const Block *k) {
    static const int Q[2][4] = {{2, 3, 3, 2}, {3, 2, 2, 3}};
    static const int PM[4][2][2] = {{{0,0},{1,1}}, {{2,2},{3,3}}, {{0,1},{1,0}}, {{2,3},{3,2}}};
    static const int RM[4][2][2] = {{{0,0},{1,1}}, {{3,3},{2,2}}, {{0,1},{1,0}}, {{3,2},{2,3}}};
    const double complex phase[4] = {1, -1, I, -I};
    int half = f->half, R = k->R;
    double worst = 0.0;
    double *dx = malloc(2 * k->n * sizeof(double));
    for (int par = 0; par < 2; ++par) for (int s = 0; s < half; ++s) for (int r = 0; r < R; ++r) {
        int id = par * half + s;
        double complex acc[4][3], in[4][3];
        for (int sp = 0; sp < 4; ++sp) for (int c = 0; c < 3; ++c) acc[sp][c] = 0;
        for (int sp = 0; sp < 4; ++sp) for (int c = 0; c < 3; ++c) { /* clover times the site itself */
            size_t at = (size_t)par * k->n + ((size_t)s * 24 + (sp * 3 + c) * 2) * R + r;
            in[sp][c] = k->x[at] + I * k->x[at + R];
        }
        for (int h = 0; h < 2; ++h) {
            double complex a[6][6];
            for (int i = 0, n = 0; i < 6; ++i) {
                a[i][i] = f->c64[id].d[h][i];
                for (int j = i + 1; j < 6; ++j, ++n) { a[i][j] = f->c64[id].u[h][n][0] + I * f->c64[id].u[h][n][1]; a[j][i] = conj(a[i][j]); }
            }
            for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) acc[2 * h + i / 3][i % 3] += a[i][j] * in[2 * h + j / 3][j % 3];
        }
        for (int mu = 0; mu < 4; ++mu) for (int back = 0; back < 2; ++back) {
            int w = f->wrap[id], n = (back ? f->bwd : f->fwd)[id * 4 + mu];
            double sign = (w & 4) || (mu == 0 && (w & (back ? 16 : 8))) ? 0.0 : mu == 0 && (w & (back ? 2 : 1)) ? 0.5 : -0.5;
            const double *rows = f->l64 + ((size_t)(back ? (1 - par) * half + n : id) * 4 + mu) * 12;
            double complex u[3][3], src[4][3];
            for (int i = 0; i < 2; ++i) for (int c = 0; c < 3; ++c) u[i][c] = rows[(i * 3 + c) * 2] + I * rows[(i * 3 + c) * 2 + 1];
            for (int c = 0; c < 3; ++c) u[2][c] = conj(u[0][(c + 1) % 3] * u[1][(c + 2) % 3] - u[0][(c + 2) % 3] * u[1][(c + 1) % 3]);
            for (int sp = 0; sp < 4; ++sp) for (int c = 0; c < 3; ++c) {
                size_t at = (size_t)(1 - par) * k->n + ((size_t)n * 24 + (sp * 3 + c) * 2) * R + r;
                src[sp][c] = k->x[at] + I * k->x[at + R];
            }
            for (int hs = 0; hs < 2; ++hs) {
                int q = Q[hs][mu];
                double complex hh[3];
                for (int c = 0; c < 3; ++c) hh[c] = src[hs][c] + phase[PM[mu][back][hs]] * src[q][c];
                for (int i = 0; i < 3; ++i) {
                    double complex v = 0;
                    for (int c = 0; c < 3; ++c) v += (back ? conj(u[c][i]) : u[i][c]) * hh[c];
                    acc[hs][i] += sign * v;
                    acc[q][i] += sign * phase[RM[mu][back][hs]] * v;
                }
            }
        }
        for (int sp = 0; sp < 4; ++sp) for (int c = 0; c < 3; ++c) {
            size_t at = (size_t)par * k->n + ((size_t)s * 24 + (sp * 3 + c) * 2) * R + r;
            dx[at] = creal(acc[sp][c]); dx[at + R] = cimag(acc[sp][c]);
        }
    }
    for (int r = 0; r < R; ++r) {
        double m = top(k, k->b, r);
        worst = worse(worst, m > 0.0 ? norm(k, k->b, dx, r, m) / norm(k, k->b, NULL, r, m) : top(k, k->x, r) == 0.0 ? 0.0 : (double)INFINITY);
    }
    free(dx);
    return worst;
}

typedef struct { int rc, matvecs, restarts, fallbacks; double res, ms; } Result;
static Result duet_at(const Field *f, Block *k, int prec_mode, double tol, int max_iters, const struct DiracDuetPolicy *p) {
    Result o = {0, -1, -1, -1, -1.0, -1.0};
    o.rc = dirac_gpu_solve_duet_f64(f->ctx, k->R, prec_mode, tol, max_iters, k->b, k->b + k->n, k->x, k->x + k->n, &o.res, &o.matvecs, &o.restarts, &o.ms, p, &o.fallbacks);
    return o;
}
static Result duet(const Field *f, Block *k, int prec_mode, int max_iters, const struct DiracDuetPolicy *p) { return duet_at(f, k, prec_mode, TOL, max_iters, p); }

/* Largest ||x - old|| / ||old|| over the lanes; a zero right-hand side must have exactly zero answers. */
static double distance(const Block *k) {
    double worst = 0.0;
    for (int r = 0; r < k->R; ++r) {
        double m = top(k, k->old, r);
        if (top(k, k->b, r) == 0.0) { CHECK(top(k, k->x, r) == 0.0); continue; }
        worst = worse(worst, m > 0.0 ? norm(k, k->x, k->old, r, m) / norm(k, k->old, NULL, r, m) : (double)INFINITY);
    }
    return worst;
}

/* Both solvers on one block. `fallbacks` is what Duet must report. */
static void compare(const char *name, const Field *f, Block *k, int prec_mode, const struct DiracDuetPolicy *p, int fallbacks) {
    double res = -1.0;
    CHECK(dirac_gpu_solve_full_f64(f->ctx, k->R, prec_mode, TOL, 2000, k->b, k->b + k->n, k->old, k->old + k->n, &res, NULL, NULL, NULL) == 0);
    Result o = duet(f, k, prec_mode, 2000, p);
    double d = distance(k);
    printf("%-28s R=%2d rc=%d res=%.2e from_old=%.2e matvecs=%d restarts=%d fallbacks=%d\n", name, k->R, o.rc, o.res, d, o.matvecs, o.restarts, o.fallbacks);
    CHECK(o.rc == 0 && o.res <= TOL && d < 1e-8 && o.matvecs > 0 && o.restarts > 0 && o.ms >= 0.0 && o.fallbacks == fallbacks);
}

static void agreement(const Field *a, const Field *b, const Field *c, const Field *d) {
    const Field *all[4] = {a, b, c, d};
    const char *name[4] = {"4^4 heavy", "4^4 light", "6x4x4x6 heavy", "6x4x4x6 light"};
    for (int i = 0; i < 4; ++i) { Block k = block(all[i], 16); compare(name[i], all[i], &k, 0, NULL, 0); CHECK(cpu_residual(all[i], &k) <= TOL); done(&k); }
    const int sizes[4] = {1, 5, 17, 32};
    for (int i = 0; i < 4; ++i) { Block k = block(c, sizes[i]); compare("block size", c, &k, 0, NULL, 0); CHECK(cpu_residual(c, &k) <= TOL); done(&k); }
    { Block k = block(a, 1); compare("SoA layout (prec_mode 2)", a, &k, 2, NULL, 0); done(&k); }
    { Block k = block(a, 3); compare("scaled fp16 Poly8 behind", a, &k, 4, NULL, 0); done(&k); }
    /* two contexts of different size and mass in turn, then tables rebuilt after a release */
    for (int i = 0; i < 2; ++i) { Block k = block(a, 2), l = block(d, 18); compare("alternating, first", a, &k, 0, NULL, 0); compare("alternating, second", d, &l, 0, NULL, 0); done(&k); done(&l); }
    dirac_gpu_release_workspace(a->ctx);
    { Block k = block(a, 2); compare("after release_workspace", a, &k, 0, NULL, 0); done(&k); }
}

static void lanes(const Field *a, const Field *b) {
    /* zero right-hand sides among good ones, and a tile of 16 that is all but one zero */
    Block k = block(b, 5);
    scale_lane(&k, 2, 0.0);
    compare("zero among good", b, &k, 0, NULL, 0);
    done(&k);
    k = block(a, 17);
    for (int r = 1; r < 17; ++r) if (r != 9) scale_lane(&k, r, 0.0);
    compare("zero tiles", a, &k, 0, NULL, 0);
    done(&k);
    k = block(a, 3);
    for (int r = 0; r < 3; ++r) scale_lane(&k, r, 0.0);
    memset(k.x, 1, 2 * k.n * sizeof(double));
    Result o = duet(a, &k, 0, 2000, NULL);
    CHECK(o.rc == 0 && o.res == 0.0 && o.fallbacks == 0 && o.matvecs == 0);
    for (int r = 0; r < 3; ++r) CHECK(top(&k, k.x, r) == 0.0);
    done(&k);
    /* the checks of this file see a single NaN, also in the answer to a zero right-hand side */
    k = block(a, 2);
    compare("before a NaN", a, &k, 0, NULL, 0);
    double kept = k.x[1];
    k.x[1] = NAN;
    CHECK(isnan(cpu_residual(a, &k)) && isnan(distance(&k)));
    k.x[1] = kept; k.x[0] = NAN;
    scale_lane(&k, 0, 0.0);
    CHECK(cpu_residual(a, &k) == INFINITY);
    done(&k);
    /* each right-hand side is scaled by itself */
    k = block(b, 4);
    scale_lane(&k, 0, 1e-150); scale_lane(&k, 1, 1e150); scale_lane(&k, 3, 1e-300);
    compare("1e-150, 1e150, 1, 1e-300", b, &k, 0, NULL, 0);
    CHECK(cpu_residual(b, &k) <= TOL);
    done(&k);
    /* NaN or Inf in one of them is reported as the present solver reports it: zeros for the whole block */
    for (int pass = 0; pass < 2; ++pass) {
        k = block(a, 17);
        k.b[pass ? k.n + 16 : 3] = pass ? INFINITY : NAN;
        memset(k.x, 1, 2 * k.n * sizeof(double)); memset(k.old, 1, 2 * k.n * sizeof(double));
        double res = 0.0, sum = 0.0;
        o = duet(a, &k, 0, 2000, NULL);
        CHECK(dirac_gpu_solve_full_f64(a->ctx, 17, 0, TOL, 2000, k.b, k.b + k.n, k.old, k.old + k.n, &res, NULL, NULL, NULL) == o.rc);
        for (size_t i = 0; i < 2 * k.n; ++i) sum += fabs(k.x[i]);
        CHECK(o.rc == BISMUTH_GPU_NOT_FINITE && isnan(o.res) && isnan(res) && sum == 0.0 && o.fallbacks == 0);
        done(&k);
    }
}

static void policies(const Field *a, const Field *d) {
    /* diverging, and slower than promised: noticed, taken over, and still right */
    const struct DiracDuetPolicy wild = {30.0, 20, 0.2}, slow = {0.0, 1, 100.0}, own = {1.2, 12, 0.5};
    Block k = block(d, 17);
    scale_lane(&k, 4, 0.0);
    compare("policy that diverges", d, &k, 0, &wild, 16);
    CHECK(cpu_residual(d, &k) <= TOL);
    compare("policy slower than claimed", d, &k, 0, &slow, 16);
    CHECK(cpu_residual(d, &k) <= TOL);
    compare("explicit policy that suits", d, &k, 0, &own, 0);
    done(&k);
    k = block(d, 1);
    compare("diverging, SoA layout", d, &k, 2, &wild, 1);
    done(&k);
    /* the stream solver shares the staging buffer a fallback borrows */
    k = block(d, 2);
    compare("before the stream", d, &k, 0, &wild, 2);
    const double *in[2] = {k.b, k.b};
    double *out[2] = {k.x, k.old}, res = 1.0;
    CHECK(dirac_gpu_solve_stream_f64(d->ctx, 2, 2, 0, TOL, 2000, in, out, &res, NULL) == 0 && res <= TOL && cpu_residual(d, &k) <= TOL);
    compare("after the stream", d, &k, 0, &wild, 2);
    done(&k);
    /* 12 applications: too few for either solver from zero, enough for the second one from the first one's iterate */
    k = block(a, 3);
    CHECK(dirac_gpu_solve_full_f64(a->ctx, 3, 0, TOL, 12, k.b, k.b + k.n, k.old, k.old + k.n, NULL, NULL, NULL, NULL) == BISMUTH_GPU_NOT_CONVERGED);
    Result o = duet(a, &k, 0, 12, NULL);
    printf("%-28s R= 3 rc=%d res=%.2e matvecs=%d fallbacks=%d\n", "warm start, 12 applications", o.rc, o.res, o.matvecs, o.fallbacks);
    CHECK(o.rc == 0 && o.fallbacks == 3 && cpu_residual(a, &k) <= TOL);
    /* nothing to apply and nothing to reach */
    o = duet(a, &k, 0, 0, NULL);
    CHECK(o.rc == BISMUTH_GPU_NOT_CONVERGED && o.fallbacks == 3 && o.matvecs == 0);
    CHECK(dirac_gpu_solve_duet_f64(a->ctx, 3, 0, 0.0, 30, k.b, k.b + k.n, k.x, k.x + k.n, NULL, NULL, NULL, NULL, NULL, NULL) == BISMUTH_GPU_NOT_CONVERGED);
    /* arguments */
    const struct DiracDuetPolicy bad = {NAN, 0, 0.0};
    CHECK(duet(a, &k, 0, 10, &bad).rc == BISMUTH_GPU_BAD_ARGUMENT);
    CHECK(duet(a, &k, 2, 10, NULL).rc == BISMUTH_GPU_BAD_ARGUMENT);
    k.R = 33;
    CHECK(duet(a, &k, 0, 10, NULL).rc == BISMUTH_GPU_BAD_ARGUMENT);
    done(&k);
}

/* No hops and clover 0.5, so x = 2 b: the same two limits as in the smoke test. */
static void limits(void) {
    Field f = field(4, 4, 4, 4, 0.5, 0.0, 7, 1);
    Block k = block(&f, 1);
    memset(k.b, 0, 2 * k.n * sizeof(double));
    k.b[k.n] = 0x1p1023;
    Result o = duet(&f, &k, 0, 500, NULL);
    CHECK(o.rc == BISMUTH_GPU_NOT_FINITE && isnan(o.res));
    k.b[k.n] = 0x1p-1024;
    o = duet(&f, &k, 0, 500, NULL);
    CHECK(o.rc == 0 && o.fallbacks == 0 && k.x[k.n] == 0x1p-1023);
    /* the largest limit is a limit like any other, and an odd one is exceeded by one application at most */
    k.b[k.n] = 1.0;
    o = duet(&f, &k, 0, INT_MAX, NULL);
    CHECK(o.rc == 0 && o.fallbacks == 0 && k.x[k.n] == 2.0);
    done(&k); drop(&f);
    f = field(4, 4, 4, 4, 4.5, 0.4, 1, 0);
    k = block(&f, 1);
    o = duet(&f, &k, 0, 1, NULL);
    CHECK(o.rc == 1 && o.fallbacks == 1 && o.matvecs == 3 && fabs(o.res / cpu_residual(&f, &k) - 1.0) < 1e-6);
    done(&k);
    /* one limit for each block of 16 and one for the fallback: 1 + 1 + 2 applications */
    k = block(&f, 17);
    o = duet(&f, &k, 0, 1, NULL);
    CHECK(o.rc == 1 && o.fallbacks == 17 && o.matvecs == 4);
    done(&k); drop(&f);
    /* clover 2: half of the smallest number rounds to zero. Only the last right-hand side fails, and that is reported. */
    f = field(4, 4, 4, 4, 2.0, 0.0, 7, 1);
    k = block(&f, 18);
    memset(k.b, 0, 2 * k.n * sizeof(double));
    for (int r = 0; r < 18; ++r) k.b[r] = r < 17 ? 1.0 : 0x1p-1074;
    o = duet(&f, &k, 0, 10, NULL);
    CHECK(o.rc == 1 && o.res == 1.0 && o.fallbacks == 1 && cpu_residual(&f, &k) == 1.0 && k.x[0] == 0.5 && k.x[17] == 0.0);
    done(&k);
    /* An error of 1e-200 is not zero because its square is: the fallback removes it. A tolerance next to the smallest
       number, for which one correction of 8 pairs is due, is no reason for more of them. */
    k = block(&f, 1);
    memset(k.b, 0, 2 * k.n * sizeof(double));
    k.b[0] = 1.0; k.b[1] = 1e-200;
    for (int half = 2; half < 4; ++half) { /* the size of such an error decides, relative to b */
        k.b[0] = half / 2.0;
        o = duet_at(&f, &k, 0, 1e-180, 10, NULL);
        CHECK(o.rc == 0 && o.fallbacks == 0 && fabs(o.res * k.b[0] / 1e-200 - 1.0) < 1e-12 && k.x[1] == 0.0);
    }
    k.b[0] = 1.0;
    o = duet_at(&f, &k, 0, 1e-320, 10, NULL);
    CHECK(o.rc == 0 && o.fallbacks == 1 && k.x[0] == 0.5 && fabs(k.x[1] / 0.5e-200 - 1.0) < 1e-15 && cpu_residual(&f, &k) < 1e-210);
    const struct DiracDuetPolicy fast = {2.0, 20, 100.0};
    k.b[1] = 0.0;
    o = duet_at(&f, &k, 0, 1e-320, 100, &fast);
    CHECK(o.rc == 0 && o.fallbacks == 0 && o.matvecs == 15 && k.x[0] == 0.5);
    done(&k); drop(&f);
}

typedef struct { const Field *f; int R, ok; } Job;
static void *worker(void *arg) {
    Job *j = arg;
    Block k = block(j->f, j->R);
    double *first = malloc(2 * k.n * sizeof(double));
    j->ok = 1;
    for (int i = 0; i < 6; ++i) {
        Result o = duet(j->f, &k, 0, 2000, NULL);
        j->ok = j->ok && o.rc == 0 && o.fallbacks == 0;
        if (i == 0) { memcpy(first, k.x, 2 * k.n * sizeof(double)); j->ok = j->ok && cpu_residual(j->f, &k) <= TOL; }
        else j->ok = j->ok && memcmp(first, k.x, 2 * k.n * sizeof(double)) == 0; /* sums per block: the same bits again */
    }
    free(first); done(&k);
    return NULL;
}
static void threads(const Field *a, const Field *d) {
    for (int same = 0; same < 2; ++same) {
        Job j[2] = {{a, 3, 0}, {same ? a : d, 17, 0}};
        pthread_t t[2];
        for (int i = 0; i < 2; ++i) CHECK(pthread_create(&t[i], NULL, worker, &j[i]) == 0);
        for (int i = 0; i < 2; ++i) { CHECK(pthread_join(t[i], NULL) == 0); CHECK(j[i].ok); }
    }
}

int main(void) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) { puts("no CUDA device"); return 1; }
    Field a = field(4, 4, 4, 4, 4.5, 0.4, 1, 0), b = field(4, 4, 4, 4, 3.8, 0.4, 1, 0),
          c = field(6, 4, 4, 6, 4.5, 0.4, 2, 0), d = field(6, 4, 4, 6, 3.8, 0.4, 2, 0);
    agreement(&a, &b, &c, &d);
    lanes(&a, &b);
    policies(&a, &d);
    limits();
    threads(&a, &d);
    drop(&a); drop(&b); drop(&c); drop(&d);
    puts(failures ? "GPU duet test FAILED" : "GPU duet test passed");
    return failures != 0;
}
