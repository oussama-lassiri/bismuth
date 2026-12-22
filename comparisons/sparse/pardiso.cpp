// Times oneMKL PARDISO: analysis, factorization and solve. BISMUTH_MKL_LIB names libmkl_rt.so.2.
#include "matrix.hpp"
#include <dlfcn.h>
typedef void (*Pardiso)(void *, const int *, const int *, const int *, const int *, const int *, const double *, const int *, const int *,
                        int *, const int *, int *, const int *, double *, double *, int *);
int main(int argc, char **argv) {
    void *lib = dlopen(getenv("BISMUTH_MKL_LIB"), RTLD_NOW);
    if (!lib) { puts(dlerror()); return 1; }
    const Pardiso pardiso = (Pardiso)dlsym(lib, "pardiso");
    ((void (*)(int))dlsym(lib, "MKL_Set_Num_Threads"))(atoi(getenv("OMP_NUM_THREADS")));
    for (int f = 1; f < argc; f++) {
        const Matrix a(argv[f]);
        const bool symmetric = a.symmetric();
        const std::vector<double> b = a.rhs();
        double best = 1e9, res = 0;
        for (int k = 0; k < 3 && (k == 0 || best < 4); k++) {
            const double t = now();
            std::vector<int> start(1, 1), col, perm(a.n);
            std::vector<double> val, x(a.n), rhs = b;
            for (int i = 0; i < a.n; i++) {
                for (int e = a.start[i]; e < a.start[i + 1]; e++) if (!symmetric || a.col[e] >= i) { col.push_back(a.col[e] + 1); val.push_back(a.val[e]); }
                start.push_back(col.size() + 1);
            }
            void *memory[64] = {};
            int iparm[64] = {}, error = 0;
            const int one = 1, zero = 0, n = a.n, type = symmetric ? 2 : 11, solve = 13, release = -1;
            iparm[0] = 1; iparm[1] = 3; iparm[7] = 2; // own settings, parallel nested dissection, two refinements
            if (symmetric) iparm[23] = 1; else { iparm[9] = 13; iparm[10] = iparm[12] = 1; }
            pardiso(memory, &one, &one, &type, &solve, &n, val.data(), start.data(), col.data(), perm.data(), &one, iparm, &zero, rhs.data(), x.data(), &error);
            best = std::min(best, now() - t);
            res = error ? NAN : a.residual(b, x);
            pardiso(memory, &one, &one, &type, &release, &n, val.data(), start.data(), col.data(), perm.data(), &one, iparm, &zero, rhs.data(), x.data(), &error);
        }
        printf("%s PARDISO %.3f s, residual %.1e\n", argv[f], best, res);
        fflush(stdout);
    }
}
