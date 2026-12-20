#include "poly.hpp"
#include "gpu_engine.hpp"
#include "library_check.hpp"
extern "C" void read_solution(void*,double*);
extern "C" void gc_start(void*);
extern "C" void gc_stop();
extern "C" void gc_on(bool);
extern "C" void gc_report();

int main(int argc,char **argv){
    check(argc==3,"field n");
    int n=std::stoi(argv[2]);
    check(n==8 || n==24,"shape");
    libraries();
    size_t stride=size_t(2)*n*n*n*n*24;
    auto op=cpu_new(argv[1],n,-0.33);
    Buffer b(stride*16,true),x(stride*16,true);
    {
        DeviceEngine gpu(op,12);
        gc_start(gpu.ctx);
        bool usable=true;
        auto run=[&](bool candidate){
            gc_on(candidate);
            int mv=0,rst=0,changes=0;
            double worst=NAN,inner=0,stages[9]={};
            auto start=Clock::now();
            int rc=-1;
            try {
                rc=batch(gpu.ctx,12,b.p,x.p,&worst,&mv,&rst,&inner,stages,&changes,false);
            } catch(const std::runtime_error &err){
                std::cout<<"REJECT "<<err.what()<<std::endl;
                usable=false;
            }
            double wall=elapsed(start);
            if(candidate) gc_report();
            std::cout<<std::setprecision(12)<<"RUN "<<(candidate?"block":"recovery")
                     <<" mv="<<mv<<" rst="<<rst<<" rc="<<rc<<" switched="<<changes
                     <<" worst="<<worst<<" call_ms_per_input="<<wall/16<<std::endl;
            if(candidate && rc==1){
                // Failed batches are not copied back by batch(). Audit them out of clock,
                // never publish them or replace the separate delivery verification.
                read_solution(gpu.ctx,x.p);
                std::array<double,16> rejected{};
#pragma omp parallel for num_threads(16)
                for(int j=0;j<16;j++)rejected[j]=cpu_check(op,x.p+j*stride,b.p+j*stride);
                std::cout<<"REJECTED_CPU errors="<<numbers(rejected)<<std::endl;
            }
            if(rc || !good(worst) || mv<=0 || rst<=0 || changes) return false;
            std::ostringstream rec;
            try{verify(op,stride,x,b,n==8,rec);}catch(const std::exception&){return false;}
            return true;
        };
        for(int i=0;i<3;i++){
            string tag="F"+std::to_string(i);
            source(op,b,tag,(n==8 ? 3+4*i : 7+8*i));
            auto first=fingerprints(b.p,stride);
            std::cout<<"TEST "<<tag<<" "<<batch_hash(first)<<std::endl;
            bool accepted=usable && run(true);
            check(first==fingerprints(b.p,stride),"modified input");
            if(!accepted)check(run(false),"invalid Pair12 fallback");
            check(first==fingerprints(b.p,stride),"modified input");
            std::cout<<"DECISION fallback_triggered="<<!accepted<<std::endl;
        }
        gc_stop();
    }
    cpu_free(op);
}
