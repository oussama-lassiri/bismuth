// Column-major dense work only. LAPACK from the benchmark host, not a crate dependency.
#include <complex>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <numeric>
using Z = std::complex<double>;
using Mat = std::vector<Z>;
static void need(bool ok,const char* why){if(!ok) throw std::runtime_error(why);}
extern "C" {
void zheev_(const char*,const char*,int*,Z*,int*,double*,Z*,int*,double*,int*);
void zgelss_(int*,int*,int*,Z*,int*,Z*,int*,double*,double*,int*,Z*,int*,double*,int*);
void zggev_(const char*,const char*,int*,Z*,int*,Z*,int*,Z*,Z*,Z*,int*,Z*,int*,Z*,int*,double*,int*);
}
static Mat part(const Mat& a,int ld,int row,int col,int m=16,int n=16){
    Mat b(m*n);
    for(int j=0;j<n;j++) std::copy_n(&a[row+ld*(j+col)],m,&b[j*m]);
    return b;
}
static void put(Mat& a,int ld,int row,int col,const Mat& b,int m=16){
    for(int i=0;i<int(b.size());i++) a[row+i%m+ld*(col+i/m)]+=b[i];
}
static Mat mul(const Mat& a,const Mat& b,int m,int k,int n){
    Mat c(m*n);
    for(int j=0;j<n;j++)for(int l=0;l<k;l++)for(int i=0;i<m;i++)
        c[i+j*m]+=a[i+l*m]*b[l+k*j];
    return c;
}
static Mat lsq(Mat a,Mat b,int m,int n,int nr,double limit,int *retained){
    int info,rank,l=32768;
    Mat work(l); std::vector<double> rw(10*n),sv(n);
    zgelss_(&m,&n,&nr,a.data(),&m,b.data(),&m,sv.data(),&limit,&rank,work.data(),&l,rw.data(),&info);
    need(!info && rank>0,"rank-deficient solve");
    if(retained)*retained=rank;
    return part(b,m,0,0,n,nr);
}
// Rank-revealing thin factorization W=V R. Keep fixed 16-column slots,
// zeroing dependent directions. Never drop the associated RHS from the LSQ.
static int whiten(Mat gram,Mat& transform,Mat& r){
    int n=16,l=1024,info;
    Z work[1024];double rw[64],v[16];
    zheev_("V","U",&n,gram.data(),&n,v,work,&l,rw,&info);
    need(info==0,"Gram spectrum");
    double cut=std::max(1e-28,1e-14*std::accumulate(v,v+16,0.));
    transform.assign(256,0);r.assign(256,0);
    int k=0;
    for(int j=15;j>=0;j--){
        need(std::isfinite(v[j]),"nonfinite QR");
        if(v[j]<=cut) continue;
        double s=std::sqrt(v[j]);
        for(int i=0;i<16;i++){
            transform[i+16*k]=gram[i+16*j]/s;
            r[k+16*i]=std::conj(gram[i+16*j])*s;
        }
        ++k;
    }
    return k;
}
static Mat harmonic(const Mat& h){
    int n=160,ld=176,l=32768,one=1,info;
    Mat a(n*n),b(n*n),alpha(n),beta(n),vec(n*n),work(l),out(n*64);
    std::vector<double> rw(8*n);
    for(int j=0;j<n;j++)for(int i=0;i<n;i++){
        b[i+n*j]=std::conj(h[j+ld*i]);
        for(int t=0;t<ld;t++)a[i+n*j]+=std::conj(h[t+ld*i])*h[t+ld*j];
    }
    Z dummy;
    zggev_("N","V",&n,a.data(),&n,b.data(),&n,alpha.data(),beta.data(),&dummy,&one,
           vec.data(),&n,work.data(),&l,rw.data(),&info);
    need(!info,"harmonic QZ");
    std::vector<std::pair<double,int>> scores;
    for(int i=0;i<n;i++)if(std::abs(beta[i])>1e-20){
        double score=std::abs(alpha[i]/beta[i]);
        if(std::isfinite(score)) scores.emplace_back(score,i);
    }
    std::sort(scores.begin(),scores.end());
    need(scores.size()>=65,"insufficient finite harmonic values");
    fprintf(stderr,"HARMONIC theta64=%.9g theta65=%.9g (filtered operator, not K)\n",scores[63].first,scores[64].first);
    int k=0;
    for(auto entry:scores){
        Mat w=part(vec,n,0,entry.second,n,1);
        for(int t=0;t<2;t++)for(int j=0;j<k;j++){
            Z s=0;for(int i=0;i<n;i++)s+=std::conj(out[i+n*j])*w[i];
            for(int i=0;i<n;i++)w[i]-=out[i+n*j]*s;
        }
        double norm=0;for(auto x:w)norm+=std::norm(x);
        if(!(norm>1e-16))continue;
        for(int i=0;i<n;i++)out[i+n*k]=w[i]/std::sqrt(norm);
        if(++k==64)break;
    }
    need(k==64,"dependent Ritz vectors");
    return out;
}
