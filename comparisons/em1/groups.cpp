#include "projection_group.hpp"
#include "schedule.hpp"
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cassert>

// Fill the GEMM destination with unique coordinate labels. The downstream
// array must be contiguous in mode, spin, source and physical time order.
int test(int count, int modes, int src, int slots, int width, int limit) {
    const std::size_t dim=4*modes;
    BasisSlots plan{count,src,slots};
    std::vector<double> out(count*dim*dim*2,-1);
    std::vector<double> work(std::size_t(limit)*modes*8*width+2,-1);
    int copies=0;
    for (int base=0; base<int(dim); base+=width) {
        const int n=std::min(width,int(dim)-base);
        ProjectionGroup g{count,modes,n,limit};
        const int batch=base/width;
        for (int i=0;i<count;++i) {
            int t=plan.sink(i,batch);
            assert(g.offset(i)+g.doubles()<=work.size()-2);
            double *dst=work.data()+1+g.offset(i);
            for(int col=0;col<4*n;col++) for(int m=0;m<modes;m++) {
                std::size_t label=t*dim*dim+(base+col%n)*dim+(col/n)*modes+m;
                *dst++=double(label*2);
                *dst++=double(label*2+1);
            }
            if (int rows=g.flush(i)) {
                assert(g.offset(i)+g.doubles()==rows*g.doubles());
                g.scatter(plan,batch,base,i,work.data()+1,out.data());
                std::fill(work.begin()+1,work.end()-1,-1);
                ++copies;
            }
        }
    }
    assert(work.front()==-1 && work.back()==-1);
    for(std::size_t k=0;k<out.size();k++) assert(out[k]==double(k));
    assert(copies==int((dim+width-1)/width)*((count+limit-1)/limit));
    return copies;
}
int main() {
    int cases=0, caps=0;
    for(int count:{2,4,6,8,16}) for(int modes:{1,3,7})
    for(int src=0;src<count;++src) for(int slots=1;slots<=count;++slots)
    for(int width:{1,2,3,8,16,31,32}) for(int limit=1;limit<=count;++limit) {
        test(count,modes,src,slots,width,limit);
        ++cases;
    }
    for(int count=2;count<=64;count+=2) for(int v:{8,64,512,13824})
    for(int n:{1,v,2*v,3*v}) for(int w=1;w<=32;w++) {
        const std::size_t bytes=std::size_t(count)*v/2*24*w*8, one=std::size_t(n)*4*w*16;
        int cap=ProjectionGroup::capacity(count,bytes,one);
        assert(cap>=1 && cap<=count && one*cap<=bytes);
        ++caps;
    }
    const std::size_t bytes=std::size_t(48)*13824/2*24*16*8, one=200*4*16*16;
    int cap=ProjectionGroup::capacity(48,bytes,one);
    int copies=test(48,200,16,4,16,cap);
    std::printf("cpu_layout_cases=%d capacity_cases=%d full_group=%d result_copies=%d projection_bytes=%zu workspace_bytes_each=%zu\n",
                cases,caps,cap,copies,one*48*50,bytes);
}
