// LP64 adapters for column-major real GEMM. Map inputs without copying.
// Use explicit vector views when one result dimension is one.
#include <Eigen/Core>

template<class T>
static void product(char ta, char tb, int m, int n, int k, T alpha, const T* a,
                    int lda, const T* b, int ldb, T beta, T* c, int ldc) {
    using namespace Eigen;
    using MatrixT = Matrix<T, Dynamic, Dynamic>;
    using VectorT = Matrix<T, Dynamic, 1>;
    using Mat = Map<const MatrixT, Unaligned, OuterStride<>>;
    using Vec = Map<const VectorT, Unaligned, InnerStride<>>;
    const Mat A(a, ta=='T'?k:m, ta=='T'?m:k, OuterStride<>(lda));
    const Mat B(b, tb=='T'?n:k, tb=='T'?k:n, OuterStride<>(ldb));
    auto apply = [&](auto &out, const auto &lhs, const auto &rhs) {
        if (beta == T(0)) out.noalias() = alpha * lhs * rhs;
        else {
            if (beta != T(1)) out *= beta;
            out.noalias() += alpha * lhs * rhs;
        }
    };
    if (m == 1) {
        const Vec x(a,k,InnerStride<>(ta=='T'?1:lda));
        Map<VectorT,Unaligned,InnerStride<>> y(c,n,InnerStride<>(ldc));
        if (tb=='T') apply(y,B,x);
        else apply(y,B.transpose(),x);
    } else if (n == 1) {
        const Vec x(b,k,InnerStride<>(tb=='T'?ldb:1));
        Map<VectorT> y(c,m);
        if (ta=='T') apply(y,A.transpose(),x);
        else apply(y,A,x);
    } else {
        Map<MatrixT,Unaligned,OuterStride<>> C(c,m,n,OuterStride<>(ldc));
        if (ta=='T' && tb=='T') apply(C,A.transpose(),B.transpose());
        else if (ta=='T') apply(C,A.transpose(),B);
        else if (tb=='T') apply(C,A,B.transpose());
        else apply(C,A,B);
    }
}

#define ENTRY(name,T) \
extern "C" void name(const char *ta, const char *tb, const int *m, const int *n, \
    const int *k, const T *alpha, const T *a, const int *lda, const T *b, \
    const int *ldb, const T *beta, T *c, const int *ldc) { \
    product(*ta,*tb,*m,*n,*k,*alpha,a,*lda,b,*ldb,*beta,c,*ldc); \
}
ENTRY(dgemm_,double)
ENTRY(sgemm_,float)
