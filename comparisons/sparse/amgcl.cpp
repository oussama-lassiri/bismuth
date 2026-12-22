// Times four AMGCL solvers with an f32 preconditioner inside an f64 iteration, setup included.
#include "matrix.hpp"
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/relaxation/chebyshev.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/cg.hpp>
using namespace amgcl;
typedef backend::builtin<double> Double;
typedef backend::builtin<float> Single;
template <class Solver> void run(const char *path, const char *name, const Matrix &a, const std::vector<double> &b) {
    double best = 1e9, res = 0;
    size_t steps = 0;
    for (int k = 0; k < 5 && best > 0 && (k == 0 || best < 4); k++) {
        const double t = now();
        typename Solver::params p;
        p.solver.tol = 1e-10; p.solver.maxiter = 1000;
        const auto view = std::tie(a.n, a.start, a.col, a.val);
        Solver solver(view, p);
        auto full = Double::copy_matrix(std::make_shared<backend::crs<double>>(view), typename Double::params());
        std::vector<double> x(a.n, 0.0);
        double e;
        std::tie(steps, e) = solver(*full, b, x);
        best = std::min(best, now() - t);
        res = a.residual(b, x);
    }
    printf("%s AMGCL %s %.3f s, %zu steps, residual %.1e\n", path, name, best, steps, res);
    fflush(stdout);
}
template <class Iteration> void all(const char *path, const Matrix &a, const std::vector<double> &b) {
    run<make_solver<amg<Single, coarsening::smoothed_aggregation, relaxation::spai0>, Iteration>>(path, "aggregation+spai0", a, b);
    run<make_solver<amg<Single, coarsening::ruge_stuben, relaxation::spai0>, Iteration>>(path, "ruge-stuben+spai0", a, b);
    run<make_solver<amg<Single, coarsening::smoothed_aggregation, relaxation::ilu0>, Iteration>>(path, "aggregation+ilu0", a, b);
    run<make_solver<amg<Single, coarsening::smoothed_aggregation, relaxation::chebyshev>, Iteration>>(path, "aggregation+chebyshev", a, b);
}
int main(int argc, char **argv) {
    for (int f = 1; f < argc; f++) {
        const Matrix a(argv[f]);
        if (a.symmetric()) all<solver::cg<Double>>(argv[f], a, a.rhs()); else all<solver::bicgstab<Double>>(argv[f], a, a.rhs());
    }
}
