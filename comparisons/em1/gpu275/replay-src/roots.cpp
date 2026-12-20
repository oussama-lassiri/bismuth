// Small, host-only spectral problem. Eigen is already part of the QUDA build.
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <complex>
#include <vector>
#include <cmath>

using Z = std::complex<double>;
using List = std::vector<Z>;

// beta[0] is discarded. Return inverse shifts 1/theta for y += (b-My)/theta.
bool replay_weights(const List &alpha, const List &beta, const List &omega, List &weights) {
    weights.clear();
    int n = int(alpha.size());
    if (!n || n > 384 || beta.size() != alpha.size() || omega.size() != alpha.size())
        return false;
    Eigen::MatrixXcd T = Eigen::MatrixXcd::Zero(n, n);
    for (int k = 0; k < n; ++k) {
        if (!(std::abs(alpha[k]) > 1e-14 && std::abs(omega[k]) > 1e-14))
            return false;
        T(k, k) = 1. / alpha[k];
        if (k + 1 < n)
            T(k + 1, k) = -1. / alpha[k];
        if (k) {
            Z t = beta[k] / alpha[k - 1];
            T(k, k) += t;
            T(k - 1, k) = -t;
        }
    }
    if (!T.allFinite())
        return false;
    Eigen::ComplexEigenSolver<Eigen::MatrixXcd> eig(T, false);
    if (eig.info() != Eigen::Success)
        return false;
    List roots;
    for (int k = 0; k < n; ++k)
        roots.push_back(eig.eigenvalues()[k]);
    for (auto v : omega)
        roots.push_back(1. / v);
    std::vector<double> score(2 * n);
    int index = 0;
    for (int k = 0; k < 2 * n; ++k) {
        double mag = std::abs(roots[k]);
        if (!(mag >= 1e-5 && mag <= 1e5))
            return false;
        if (mag > std::abs(roots[index]))
            index = k;
    }
    // Greedy Leja on M, in log space. No assumption of conjugate pairs.
    List result;
    for (int i = 0; i < 2 * n; ++i) {
        Z z = roots[index];
        result.push_back(1. / z);
        score[index] = -INFINITY;
        for (int k = 0; k < 2 * n; ++k)
            score[k] += std::log(std::max(1e-300, std::abs(roots[k] - z)));
        index = int(std::max_element(score.begin(), score.end()) - score.begin());
    }
    weights.swap(result);
    return true;
}
