/*
 * hb.c  -  SU(3) Wilson plaquette action, Cabibbo-Marinari heat bath
 *          (Kennedy-Pendleton SU(2) subgroup sampling, 3 subgroups)
 *          + SU(2)-subgroup overrelaxation, checkerboarded, OpenMP.
 *
 * Lattice N0 x N1 x N2 x N3 (openQCD order, x0 = time), periodic in all
 * directions. Output in openQCD-2.4.3 export_cnfg format:
 *   int32 N0,N1,N2,N3 ; double plaq = sum_p Re tr U_p / (6*V) ;
 *   then for x0,x1,x2,x3 (x3 fastest), for each ODD point (x0+x1+x2+x3 odd),
 *   the 8 links U(x,0),U(x-0,0),U(x,1),U(x-1,1),...,U(x,3),U(x-3,3), each
 *   as 9 complex doubles row-major (c11,c12,...,c33), little endian.
 *
 * usage: hb N0 N1 N2 N3 beta seed niter nor outprefix save_every [start_cnfg|hot|cold]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <stdint.h>
#include <omp.h>
#include <time.h>

typedef double complex cplx;
typedef struct { cplx m[3][3]; } su3;

static int N[4];
static long V;
static su3 *U;          /* U[s*4+mu] */
static int *up, *dn;    /* up[s*4+mu] */
static long *par_sites[2];
static long npar[2];
static double beta;

/* ---------------- RNG: xoshiro256** per thread ---------------- */
typedef struct { uint64_t s[4]; } rng_t;
static rng_t *rngs;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t xnext(rng_t *r) {
  uint64_t *s = r->s;
  uint64_t res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
  s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
  return res;
}
/* uniform in (0,1] */
static inline double urand(rng_t *r) { return ((xnext(r) >> 11) + 1) * (1.0 / 9007199254740992.0); }
static uint64_t splitmix(uint64_t *x) {
  uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/* ---------------- SU(3) helpers ---------------- */
static inline void mul(su3 *c, const su3 *a, const su3 *b) {
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
    c->m[i][j] = a->m[i][0] * b->m[0][j] + a->m[i][1] * b->m[1][j] + a->m[i][2] * b->m[2][j];
}
static inline void mul_nd(su3 *c, const su3 *a, const su3 *b) { /* a b^dag */
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
    c->m[i][j] = a->m[i][0] * conj(b->m[j][0]) + a->m[i][1] * conj(b->m[j][1]) + a->m[i][2] * conj(b->m[j][2]);
}
static inline void mul_dd(su3 *c, const su3 *a, const su3 *b) { /* a^dag b^dag */
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
    c->m[i][j] = conj(a->m[0][i] * b->m[j][0] + a->m[1][i] * b->m[j][1] + a->m[2][i] * b->m[j][2]);
}
static inline void mul_dn(su3 *c, const su3 *a, const su3 *b) { /* a^dag b */
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
    c->m[i][j] = conj(a->m[0][i]) * b->m[0][j] + conj(a->m[1][i]) * b->m[1][j] + conj(a->m[2][i]) * b->m[2][j];
}
static inline void acc(su3 *a, const su3 *b) {
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) a->m[i][j] += b->m[i][j];
}
static inline double retr(const su3 *a) { return creal(a->m[0][0] + a->m[1][1] + a->m[2][2]); }

static void reunit(su3 *u) {
  cplx *r0 = u->m[0], *r1 = u->m[1], *r2 = u->m[2];
  double n = 0; for (int k = 0; k < 3; k++) n += creal(r0[k] * conj(r0[k]));
  n = 1.0 / sqrt(n); for (int k = 0; k < 3; k++) r0[k] *= n;
  cplx p = 0; for (int k = 0; k < 3; k++) p += conj(r0[k]) * r1[k];
  for (int k = 0; k < 3; k++) r1[k] -= p * r0[k];
  n = 0; for (int k = 0; k < 3; k++) n += creal(r1[k] * conj(r1[k]));
  n = 1.0 / sqrt(n); for (int k = 0; k < 3; k++) r1[k] *= n;
  r2[0] = conj(r0[1] * r1[2] - r0[2] * r1[1]);
  r2[1] = conj(r0[2] * r1[0] - r0[0] * r1[2]);
  r2[2] = conj(r0[0] * r1[1] - r0[1] * r1[0]);
}

static void random_su3(su3 *u, rng_t *r) {
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    double a = sqrt(-2 * log(urand(r))), b = 2 * M_PI * urand(r);
    u->m[i][j] = a * cos(b) + I * a * sin(b);
  }
  reunit(u);
}

/* ---------------- lattice geometry ---------------- */
static inline long lex(const int *x) { return ((long)(x[0] * N[1] + x[1]) * N[2] + x[2]) * N[3] + x[3]; }
static void geometry(void) {
  V = (long)N[0] * N[1] * N[2] * N[3];
  up = malloc(sizeof(int) * V * 4); dn = malloc(sizeof(int) * V * 4);
  par_sites[0] = malloc(sizeof(long) * V / 2); par_sites[1] = malloc(sizeof(long) * V / 2);
  npar[0] = npar[1] = 0;
  int x[4];
  for (x[0] = 0; x[0] < N[0]; x[0]++) for (x[1] = 0; x[1] < N[1]; x[1]++)
  for (x[2] = 0; x[2] < N[2]; x[2]++) for (x[3] = 0; x[3] < N[3]; x[3]++) {
    long s = lex(x);
    int p = (x[0] + x[1] + x[2] + x[3]) & 1;
    par_sites[p][npar[p]++] = s;
    for (int mu = 0; mu < 4; mu++) {
      int y[4]; memcpy(y, x, sizeof y);
      y[mu] = (x[mu] + 1) % N[mu]; up[s * 4 + mu] = (int)lex(y);
      y[mu] = (x[mu] - 1 + N[mu]) % N[mu]; dn[s * 4 + mu] = (int)lex(y);
    }
  }
}

static void staple(long s, int mu, su3 *A) {
  su3 T, T2;
  memset(A, 0, sizeof *A);
  long sp = up[s * 4 + mu];
  for (int nu = 0; nu < 4; nu++) {
    if (nu == mu) continue;
    long sn = up[s * 4 + nu], sd = dn[s * 4 + nu], spd = up[sd * 4 + mu];
    /* U(x+mu,nu) U(x+nu,mu)^dag U(x,nu)^dag */
    mul_nd(&T, &U[sp * 4 + nu], &U[sn * 4 + mu]);
    mul_nd(&T2, &T, &U[s * 4 + nu]);
    acc(A, &T2);
    /* U(x+mu-nu,nu)^dag U(x-nu,mu)^dag U(x-nu,nu) */
    mul_dd(&T, &U[spd * 4 + nu], &U[sd * 4 + mu]);
    mul(&T2, &T, &U[sd * 4 + nu]);
    acc(A, &T2);
  }
}

static const int sg[3][2] = {{0, 1}, {1, 2}, {0, 2}};

/* left-multiply rows i,j of M by 2x2 matrix R */
static inline void rot_rows(su3 *M, int i, int j, cplx R[2][2]) {
  for (int k = 0; k < 3; k++) {
    cplx a = M->m[i][k], b = M->m[j][k];
    M->m[i][k] = R[0][0] * a + R[0][1] * b;
    M->m[j][k] = R[1][0] * a + R[1][1] * b;
  }
}

/* mode 0: heat bath, 1: overrelaxation */
static void update_link(long s, int mu, int mode, rng_t *r) {
  su3 A, W;
  su3 *u = &U[s * 4 + mu];
  staple(s, mu, &A);
  mul(&W, u, &A);
  for (int g = 0; g < 3; g++) {
    int i = sg[g][0], j = sg[g][1];
    double r0 = 0.5 * creal(W.m[i][i] + W.m[j][j]);
    double r1 = 0.5 * cimag(W.m[i][j] + W.m[j][i]);
    double r2 = 0.5 * creal(W.m[i][j] - W.m[j][i]);
    double r3 = 0.5 * cimag(W.m[i][i] - W.m[j][j]);
    double k = sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    if (k < 1e-14) continue;
    double ik = 1.0 / k;
    r0 *= ik; r1 *= ik; r2 *= ik; r3 *= ik;
    /* Vd = V^dag, V = [[r0+i r3, r2+i r1],[-r2+i r1, r0-i r3]] */
    cplx Vd[2][2] = {{r0 - I * r3, -r2 - I * r1}, {r2 - I * r1, r0 + I * r3}};
    cplx R[2][2];
    if (mode == 1) {
      for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++)
        R[a][b] = Vd[a][0] * Vd[0][b] + Vd[a][1] * Vd[1][b];
    } else {
      double alpha = 2.0 * beta * k / 3.0, d;
      for (;;) {
        double u1 = urand(r), u2 = urand(r), u3 = urand(r), u4 = urand(r);
        double c = cos(2 * M_PI * u2);
        d = -(log(u1) + c * c * log(u3)) / alpha;
        if (u4 * u4 <= 1.0 - 0.5 * d) break;
      }
      double a0 = 1.0 - d, rad = sqrt(fmax(0.0, 1.0 - a0 * a0));
      double ct = 2.0 * urand(r) - 1.0, st = sqrt(fmax(0.0, 1.0 - ct * ct)), ph = 2 * M_PI * urand(r);
      double a1 = rad * st * cos(ph), a2 = rad * st * sin(ph), a3 = rad * ct;
      cplx X[2][2] = {{a0 + I * a3, a2 + I * a1}, {-a2 + I * a1, a0 - I * a3}};
      for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++)
        R[a][b] = X[a][0] * Vd[0][b] + X[a][1] * Vd[1][b];
    }
    rot_rows(u, i, j, R);
    rot_rows(&W, i, j, R);
  }
}

static void sweep(int mode) {
  for (int mu = 0; mu < 4; mu++)
    for (int p = 0; p < 2; p++) {
#pragma omp parallel
      {
        rng_t *r = &rngs[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (long n = 0; n < npar[p]; n++) update_link(par_sites[p][n], mu, mode, r);
      }
    }
}

static void reunit_all(void) {
#pragma omp parallel for schedule(static)
  for (long n = 0; n < V * 4; n++) reunit(&U[n]);
}

/* returns sum over all 6V plaquettes of Re tr U_p ; also time-space / space-space split */
static double plaq_sum(double *pts, double *pss) {
  long double tot = 0, ts = 0;
#pragma omp parallel
  {
    long double lt = 0, lts = 0;
#pragma omp for schedule(static)
    for (long s = 0; s < V; s++) {
      su3 T, T2;
      for (int mu = 0; mu < 4; mu++) for (int nu = mu + 1; nu < 4; nu++) {
        mul(&T, &U[s * 4 + mu], &U[up[s * 4 + mu] * 4 + nu]);
        mul_nd(&T2, &T, &U[up[s * 4 + nu] * 4 + mu]);
        su3 T3; mul_nd(&T3, &T2, &U[s * 4 + nu]);
        double v = retr(&T3);
        lt += v; if (mu == 0) lts += v;
      }
    }
#pragma omp critical
    { tot += lt; ts += lts; }
  }
  if (pts) *pts = (double)(ts / (3.0L * V * 3.0L));
  if (pss) *pss = (double)((tot - ts) / (3.0L * V * 3.0L));
  return (double)tot;
}

static double poly_abs(void) {
  /* |spatial average of Polyakov loop in direction 0| */
  long ns = V / N[0];
  double sr = 0, si = 0;
#pragma omp parallel for reduction(+:sr,si) schedule(static)
  for (long k = 0; k < ns; k++) {
    su3 P = U[k * 4 + 0], T; long s = k;
    for (int t = 1; t < N[0]; t++) { s = up[s * 4 + 0]; mul(&T, &P, &U[s * 4 + 0]); P = T; }
    cplx tr = P.m[0][0] + P.m[1][1] + P.m[2][2];
    sr += creal(tr) / 3; si += cimag(tr) / 3;
  }
  return sqrt(sr * sr + si * si) / ns;
}

/* ---------------- openQCD export format I/O (little-endian host) ---------------- */
static void write_cnfg(const char *fn) {
  char tmp[1024]; snprintf(tmp, sizeof tmp, "%s.tmp", fn);
  FILE *f = fopen(tmp, "wb");
  if (!f) { perror("write"); exit(1); }
  int32_t ls[4] = {N[0], N[1], N[2], N[3]};
  double plaq = plaq_sum(NULL, NULL) / (6.0 * V);
  fwrite(ls, 4, 4, f); fwrite(&plaq, 8, 1, f);
  int x[4];
  su3 *buf = malloc(sizeof(su3) * 8 * N[3]);
  for (x[0] = 0; x[0] < N[0]; x[0]++) for (x[1] = 0; x[1] < N[1]; x[1]++)
  for (x[2] = 0; x[2] < N[2]; x[2]++) {
    int nb = 0;
    for (x[3] = 0; x[3] < N[3]; x[3]++) {
      if (((x[0] + x[1] + x[2] + x[3]) & 1) == 0) continue;
      long s = lex(x);
      for (int mu = 0; mu < 4; mu++) {
        buf[nb++] = U[s * 4 + mu];
        buf[nb++] = U[dn[s * 4 + mu] * 4 + mu];
      }
    }
    if (fwrite(buf, sizeof(su3), nb, f) != (size_t)nb) { perror("fwrite"); exit(1); }
  }
  free(buf);
  fclose(f);
  rename(tmp, fn);
}

static void read_cnfg(const char *fn) {
  FILE *f = fopen(fn, "rb");
  if (!f) { perror("read"); exit(1); }
  int32_t ls[4]; double plaq;
  if (fread(ls, 4, 4, f) != 4 || fread(&plaq, 8, 1, f) != 1) { fprintf(stderr, "bad header\n"); exit(1); }
  for (int k = 0; k < 4; k++) if (ls[k] != N[k]) { fprintf(stderr, "size mismatch\n"); exit(1); }
  int x[4];
  su3 *buf = malloc(sizeof(su3) * 8 * N[3]);
  for (x[0] = 0; x[0] < N[0]; x[0]++) for (x[1] = 0; x[1] < N[1]; x[1]++)
  for (x[2] = 0; x[2] < N[2]; x[2]++) {
    size_t nb = 4 * N[3];
    if (fread(buf, sizeof(su3), nb, f) != nb) { fprintf(stderr, "short read\n"); exit(1); }
    int k = 0;
    for (x[3] = 0; x[3] < N[3]; x[3]++) {
      if (((x[0] + x[1] + x[2] + x[3]) & 1) == 0) continue;
      long s = lex(x);
      for (int mu = 0; mu < 4; mu++) {
        U[s * 4 + mu] = buf[k++];
        U[dn[s * 4 + mu] * 4 + mu] = buf[k++];
      }
    }
  }
  free(buf); fclose(f);
  double p2 = plaq_sum(NULL, NULL) / (6.0 * V);
  printf("# read %s: stored plaq %.15f recomputed %.15f diff %.3e\n", fn, plaq, p2, plaq - p2);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

int main(int argc, char **argv) {
  if (argc < 12) {
    fprintf(stderr, "usage: %s N0 N1 N2 N3 beta seed niter nor outprefix save_every start(hot|cold|file) [first_iter]\n", argv[0]);
    return 1;
  }
  for (int k = 0; k < 4; k++) N[k] = atoi(argv[1 + k]);
  beta = atof(argv[5]);
  uint64_t seed = strtoull(argv[6], 0, 10);
  int niter = atoi(argv[7]), nor = atoi(argv[8]);
  const char *out = argv[9];
  int save_every = atoi(argv[10]);
  const char *start = argv[11];
  int first = argc > 12 ? atoi(argv[12]) : 0;
  for (int k = 0; k < 4; k++) if (N[k] % 2) { fprintf(stderr, "even sizes needed\n"); return 1; }
  geometry();
  U = malloc(sizeof(su3) * V * 4);
  int nt = omp_get_max_threads();
  rngs = malloc(sizeof(rng_t) * nt);
  uint64_t sm = seed * 0x100000001b3ULL + (uint64_t)first * 7919ULL;
  for (int t = 0; t < nt; t++) for (int k = 0; k < 4; k++) rngs[t].s[k] = splitmix(&sm);
  if (!strcmp(start, "cold")) {
    for (long n = 0; n < V * 4; n++) { memset(&U[n], 0, sizeof(su3)); for (int i = 0; i < 3; i++) U[n].m[i][i] = 1; }
  } else if (!strcmp(start, "hot")) {
    for (long n = 0; n < V * 4; n++) random_su3(&U[n], &rngs[0]);
  } else read_cnfg(start);
  printf("# hb: %dx%dx%dx%d beta=%.6f seed=%llu niter=%d nor=%d threads=%d start=%s first=%d\n",
         N[0], N[1], N[2], N[3], beta, (unsigned long long)seed, niter, nor, nt, start, first);
  printf("# iter  plaq(avg Re tr/3)  plaq_ts  plaq_ss  |Polyakov|  sec/iter\n");
  fflush(stdout);
  char fn[1024];
  for (int it = first + 1; it <= first + niter; it++) {
    double t0 = now();
    sweep(0);
    for (int o = 0; o < nor; o++) sweep(1);
    reunit_all();
    double pts, pss;
    double ps = plaq_sum(&pts, &pss) / (18.0 * V);
    printf("%6d %.10f %.10f %.10f %.6f %.3f\n", it, ps, pts, pss, poly_abs(), now() - t0);
    fflush(stdout);
    if (save_every > 0 && it % save_every == 0) {
      snprintf(fn, sizeof fn, "%s_it%d", out, it);
      write_cnfg(fn);
    }
  }
  write_cnfg(out);
  printf("# wrote %s\n", out);
  return 0;
}
