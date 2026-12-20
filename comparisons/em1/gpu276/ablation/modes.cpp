// Spatial covariant Laplacian on one slice, using the same openQCD import as the rival.
#include "gauge.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <iomanip>
using namespace Eigen;
using C = std::complex<double>;
using LapMatrix = SparseMatrix<C>;
using Lattice = LatticeMap;

LapMatrix laplacian(const Lattice &lat, int t, int n) {
    int v = n*n*n;
    std::vector<Triplet<C>> entries;
    entries.reserve(57*v);
    for (int i = 0; i < v; ++i) {
        for (int a = 0; a < 3; ++a) entries.emplace_back(3*i+a, 3*i+a, 6.);
        int s = n*n;
        for (int mu = 0; mu < 3; ++mu, s /= n) {
            int j = i + s - ((i/s)%n == n-1 ? n*s : 0);
            const double *u = lat.links[mu].data() + 18*lat.index[t*v+i];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) {
                    int p = 2*(3*a+b);
                    C z(-u[p], -u[p+1]);
                    entries.emplace_back(3*i+a, 3*j+b, z);
                    entries.emplace_back(3*j+b, 3*i+a, std::conj(z));
                }
        }
    }
    LapMatrix L(3*v,3*v);
    L.setFromTriplets(entries.begin(),entries.end());
    return L;
}

MatrixXcd lowest(const LapMatrix &L, int t) {
    constexpr int limit = 512;
    int m = L.rows();
    MatrixXcd Q(m,limit);
    VectorXd diag(limit), off(limit);
    // Deterministic broad start independent of the random control vectors.
    for (int i=0;i<m;++i) Q(i,0)=C(std::sin(i*1.234),std::cos(i*7.891));
    Q.col(0).normalize();
    VectorXcd a(m),b(m);
    for (int k=1; k<=limit; ++k) {
        // Lanczos on (I-L/12)^8, monotone on [0,12]; certify on unfiltered L.
        a = Q.col(k-1);
        for (int p=0; p<8; ++p) {
            b.noalias() = L*a;
            a -= b/12.;
        }
        diag[k-1] = Q.col(k-1).dot(a).real();
        auto q = Q.leftCols(k);
        for (int pass=0;pass<2;++pass) {
            VectorXcd h = q.adjoint()*a;
            a.noalias() -= q*h;
        }
        off[k-1] = a.norm();
        if (k%32==0) {
            SelfAdjointEigenSolver<MatrixXd> ev;
            ev.computeFromTridiagonal(diag.head(k),off.head(k-1));
            Lattice::require(ev.info()==Success,"Ritz failure");
            MatrixXcd u = q * ev.eigenvectors().rightCols(8).rowwise().reverse().cast<C>();
            MatrixXcd Lu = L*u;
            VectorXd d = (u.adjoint()*Lu).diagonal().real();
            double err = (Lu-u*d.asDiagonal()).colwise().norm().maxCoeff();
            double orth = (u.adjoint()*u-MatrixXcd::Identity(8,8)).norm();
            if (err<=1e-9 && orth<=1e-10 && d.allFinite() && d.minCoeff()>=-1e-10 &&
                std::is_sorted(d.data(),d.data()+8)) {
                std::cout << std::setprecision(17) << "MODES " << t << " " << k << " "
                          << err << " " << orth << " " << d.transpose() << std::endl;
                return u;
            }
        }
        Lattice::require(off[k-1]>1e-14,"Lanczos breakdown");
        if (k<limit) Q.col(k)=a/off[k-1];
    }
    throw std::runtime_error("unconverged spatial modes");
}

int main(int argc,char **argv) {
    Lattice::require(argc==3,"gauge output");
    Lattice lat(argv[1]);
    int n = lat.dims[1];
    Lattice::require(lat.dims==std::array<int,4>{2*n,n,n,n} && (n==8 || n==24),"shape");
    std::ofstream out(argv[2],std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    for (int t : {n,2*n-1}) {
        auto u = lowest(laplacian(lat,t,n),t);
        out.write(reinterpret_cast<const char*>(u.data()),u.size()*sizeof(C));
    }
    out.close();
}
