#pragma once
#include <cstddef>
#include <cstring>

// Host-side layout shared by the GPU trial and CPU index tests.
// Each projection is n_ev by 4 * width in column-major complex doubles.
struct ProjectionGroup {
    int count, modes, width, limit;
    static int capacity(int count, std::size_t bytes, std::size_t slice) {
        const std::size_t k = bytes/slice;
        return k >= std::size_t(count) ? count : int(k);
    }
    std::size_t doubles() const { return std::size_t(modes)*8*width; }
    std::size_t offset(int i) const { return (i%limit)*doubles(); }
    int flush(int i) const {
        return i+1==count || (i+1)%limit==0 ? i%limit+1 : 0;
    }
    template<class Slots>
    void scatter(const Slots &plan, int batch, int r0, int last,
                 const double *host, double *taus) const {
        const int rows = flush(last);
        const std::size_t dim = std::size_t(modes)*4;
        for (int p=0; p<rows; ++p) {
            const int t=plan.sink(last+1-rows+p,batch);
            for (int sp=0;sp<4;++sp) for (int j=0;j<width;++j) {
                std::size_t target=((std::size_t(t)*dim+r0+j)*dim+sp*modes)*2;
                std::size_t source=p*doubles()+std::size_t(sp*width+j)*modes*2;
                std::memcpy(taus+target,host+source,std::size_t(modes)*16);
            }
        }
    }
};
