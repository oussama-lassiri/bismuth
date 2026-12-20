// Residual from the QR least-squares coefficients must equal the factored
// polynomial applied to e_1. Non-real entries catch a missing conjugate.
#include <cassert>
#include <complex>
#include <cstdio>
#include <vector>
using Z = std::complex<double>;
using List = std::vector<Z>;
bool harmonic(const List &, int, int, List &, List &);

int main() {
    constexpr int n=4, ld=6;
    List H(ld*n), y, weights;
    for (int j=0;j<n;++j) {
        H[ld*j+j]={1.+.2*j,.1*j};
        H[ld*j+j+1]=(j==n-1 ? .4 : 1.e-4);
        for (int i=0;i<j;++i) H[ld*j+i]={.2,-.1};
    }
    assert(harmonic(H,ld,n,y,weights) && weights.size()==n && y.size()==n);
    List r(n+1), exact(n+1);
    r[0]=exact[0]=1.;
    for (int i=0;i<=n;++i)
        for (int j=0;j<n;++j) exact[i]-=H[j*ld+i]*y[j];
    for (Z w: weights) {
        List prev=r;
        for (int i=0;i<=n;++i)
            for (int j=0;j<n;++j) r[i]-=w*H[j*ld+i]*prev[j];
    }
    for (int i=0;i<=n;++i) assert(std::abs(r[i]-exact[i])<1e-13);
    H[0]=NAN;
    assert(!harmonic(H,ld,n,y,weights));
    puts("PASS harmonic residual polynomial");
}
