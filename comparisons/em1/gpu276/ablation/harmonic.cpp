// FP64 least squares and harmonic Ritz roots for the optional, unrestarted teacher.
#include <Eigen/Eigenvalues>
#include <vector>
#include <complex>
#include <cmath>

using Z = std::complex<double>;
using List = std::vector<Z>;
using namespace Eigen;

bool harmonic(const List &h, int ld, int k, List &coeff, List &weights) {
    auto H = Map<const MatrixXcd>(h.data(),ld,k).topRows(k+1).eval();
    if (!H.allFinite()) return false;
    VectorXcd rhs = VectorXcd::Unit(k+1,0);
    VectorXcd y = H.householderQr().solve(rhs);
    if (!y.allFinite() || !((H*y-rhs).norm() <= 3e-11)) return false;
    MatrixXcd T = H.topRows(k);
    VectorXcd e = VectorXcd::Unit(k,k-1);
    VectorXcd d = T.adjoint().partialPivLu().solve(e);
    if (!d.allFinite() || !((T.adjoint()*d-e).norm() < 1e-10)) return false;
    T.col(k-1) += std::norm(H(k,k-1))*d;
    ComplexEigenSolver<MatrixXcd> ev(T,false);
    if (ev.info()!=Success || !ev.eigenvalues().allFinite()) return false;
    const auto &z=ev.eigenvalues();
    if (z.cwiseAbs().minCoeff()<1e-5 || z.cwiseAbs().maxCoeff()>1e5) return false;
    // Leja on M=I-K, same ordering convention as BiCGStab.
    Index p;
    z.cwiseAbs().maxCoeff(&p);
    VectorXd score=VectorXd::Zero(k);
    for (int j=0;j<k;++j) {
        weights.push_back(1./z[p]);
        score[p]=-INFINITY;
        for (int i=0;i<k;++i)
            score[i]+=std::log(std::max(1e-300,std::abs(z[i]-z[p])));
        score.maxCoeff(&p);
    }
    coeff.assign(y.data(),y.data()+k);
    return true;
}
