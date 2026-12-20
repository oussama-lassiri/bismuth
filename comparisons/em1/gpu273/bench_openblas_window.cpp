// Validation only. No timing comparison with a resident A100 run.
#include "gpu_engine.hpp"
#include "library_check.hpp"
#include "check_slice.hpp"
#include <cublas_v2.h>
extern "C" {
void form(int, int, int, bool, double *, double *, double *);
void project(cublasHandle_t, int, int, bool, double *, double *, double *, double *, double *, double *);
void read_solution(void *, double *);
}
struct Workspace {
    double *p = nullptr;
    explicit Workspace(size_t n) { cuda_ok(cudaMalloc(&p, n*sizeof(double))); }
    Workspace(const Workspace &) = delete;
    ~Workspace() { cuda_ok(cudaFree(p)); }
};

int main(int argc,char **argv) {
    check(argc == 2, "output path required");
    libraries();
    constexpr int n=24, v=n*n*n, stride=2*n*v*24, block=800*800*2;
    constexpr size_t slice=200*v*6, len=2*n*slice, count=2*n*block;
    Buffer basis(len,true);
    std::ifstream file("basis24",std::ios::binary);
    check(file.read((char*)basis.p,len*8) && file.peek()==EOF,"basis size");
    auto op=cpu_new("0x52660b",n,-0.33);
    {
        DeviceEngine bi(op,12);
        Workspace stage(slice), table(count), scratch(6*v*64);
        Buffer report(count,true), source(stride*16,true), answer(stride*16,true);
        cublasHandle_t handle;
        check(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"cuBLAS");
        auto p=bi.buf;
        double worst=0;
        for(int col=0;col<800;col+=16){
            cuda_ok(cudaMemcpy(stage.p,basis.p+n*slice,slice*8,cudaMemcpyHostToDevice));
            form(n,n,col,false,p[0],p[1],stage.p);
            auto result=bi.solve();
            project(handle,n,col,false,p[2],p[3],basis.p,scratch.p,table.p,stage.p);
            read_solution(bi.ctx,answer.p);
            for(int s=0;s<2*n;s++){
                size_t off=s*block+col*1600;
                cuda_ok(cudaMemcpy(report.p+off,table.p+off,16*1600*8,cudaMemcpyDeviceToHost));
            }
            double err=validate_tile(op,n,n,col,basis.p,answer,source,report.p);
            check(good(err),"projection");
            worst=std::max(worst,err);
            std::cout<<"TILE {\"k\":"<<col/16<<result.details<<"}"<<std::endl;
        }
        check(std::all_of(report.p,report.p+count,[](double a){return std::isfinite(a);}),"matrix");
        std::ofstream out(argv[1],std::ios::binary);
        out.write((char*)report.p,count*8);
        out.close();
        check(bool(out),"write result");
        check(cublasDestroy(handle)==CUBLAS_STATUS_SUCCESS,"cuBLAS destroy");
        std::cout<<"STREAM columns=800 worst_projection="<<worst<<std::endl;
    }
    cpu_free(op);
}
