#include "gpu_engine.hpp"
#include "library_check.hpp"
#include "check_slice.hpp"
#include <cublas_v2.h>
#include <memory>

extern "C" {
void form(int, int, int, bool, double *, double *, double *);
void project(cublasHandle_t, int, int, bool, double *, double *, double *, double *, double *);
void read_solution(void *, double *);
}
struct DeviceArray {
    size_t count;
    double *p = nullptr;
    explicit DeviceArray(size_t n) : count(n) {
        if (n)
            cuda_ok(cudaMalloc(&p, n * 8));
    }
    DeviceArray(const DeviceArray &) = delete;
    ~DeviceArray() {
        if (p)
            cuda_ok(cudaFree(p));
    }
};

// Independent forward and reverse solves; only the two cross-blocks go to disk.
int main() {
    libraries();
    constexpr int n=8, v=n*n*n, stride=2*n*v*24, len=2*n*200*v*6, block=800*800*2;
    std::vector<double> basis(len);
    std::ifstream file("basis8",std::ios::binary);
    check(file.read((char*)basis.data(),len*8) && file.peek()==EOF,"basis size");
    auto op=cpu_new("0x526600",n,-0.33);
    {
        DeviceEngine bi(op,12);
        DeviceArray V(len),T(2*n*block),scratch(6*v*64);
        Buffer report(2*n*block,true),source(stride*16,true),answer(stride*16,true);
        cuda_ok(cudaMemcpy(V.p,basis.data(),len*8,cudaMemcpyHostToDevice));
        cublasHandle_t handle;
        check(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"cuBLAS");
        auto p=bi.buf;
        for(int start:{7,8}){
            double worst=0;
            for(int col=0;col<800;col+=16){
                form(n,start,col,false,p[0],p[1],V.p);
                auto result=bi.solve();
                project(handle,n,col,false,p[2],p[3],V.p,scratch.p,T.p);
                read_solution(bi.ctx,answer.p);
                for(int s=0;s<2*n;s++){
                    size_t off=s*block+col*1600;
                    cuda_ok(cudaMemcpy(report.p+off,T.p+off,16*1600*8,cudaMemcpyDeviceToHost));
                }
                double err=validate_tile(op,n,start,col,basis.data(),answer,source,report.p);
                check(good(err),"projection");
                worst=std::max(worst,err);
                std::cout<<"TILE "<<start<<" "<<col<<result.details<<std::endl;
            }
            check(std::all_of(report.p,report.p+2*n*block,[](double a){return std::isfinite(a);}),"matrix");
            std::ofstream out("start"+std::to_string(start)+".block",std::ios::binary);
            out.write((char*)(report.p+(15-start)*block),block*8);
            out.close();
            check(bool(out),"write block");
            std::cout<<"SLICE "<<start<<" columns=800 worst_projection="<<worst<<std::endl;
        }
        check(cublasDestroy(handle)==CUBLAS_STATUS_SUCCESS,"cuBLAS destroy");
    }
    cpu_free(op);
}
