#include "poly.hpp"
#include "gpu_engine.hpp"
#include "library_check.hpp"
#include <complex>
extern "C" int shad_begin(void*);
extern "C" int shad_gram(void*);
extern "C" int shad_install(int,const void*,const void*);
extern "C" void shad_end();
extern "C" double shad_probe();
extern "C" double shad_time(int*);

struct Telemetry {
    double setup, projection, condition;
    size_t dropped;
    bool fallback;
};
extern "C" bool shad_accept(double,size_t,size_t,bool,Telemetry);
static int prepare(int rank,Telemetry &metrics) {
    auto t=Clock::now();
    std::vector<std::complex<double>> mats(3*128*128),coef(128*rank);
#ifdef SHAD_FP64
    std::vector<std::complex<double>> inverse(rank*rank);
#else
    std::vector<std::complex<float>> inverse(rank*rank);
#endif
    if(shad_gram(mats.data())!=8) return -1;
    double gram=elapsed(t);
    {
        std::ofstream out("pencil.bin",std::ios::binary);
        check(bool(out.write((char*)mats.data(),16*mats.size()).flush()),"write pencil");
    }
    string command=rank==64?"python3 -B ritz.py 64":"python3 -B ritz.py 32";
#ifdef SHAD_FP64
    command+=" double";
#endif
    int rc=std::system(command.c_str());
    if(rc) return -1;
    auto read=[](const char *name,auto &v) {
        std::ifstream in(name,std::ios::binary);
        check(in.read((char*)v.data(),v.size()*sizeof(v[0])) && in.peek()==EOF,"bad coefficients");
        for(auto z:v) check(std::isfinite(z.real())&&std::isfinite(z.imag()),"nonfinite basis");
    };
    read("coef.bin",coef);
    read("inverse.bin",inverse);
    std::ifstream meta("ritz.meta");
    check(bool(meta>>metrics.condition>>metrics.dropped),"missing metadata");
    double extracted=elapsed(t);
    rc=shad_install(rank,coef.data(),inverse.data());
    metrics.setup=elapsed(t);
    std::cout<<"SETUP gram_ms="<<gram<<" cpu_io_ms="<<extracted-gram<<" total_ms="<<elapsed(t)<<std::endl;
    return rc;
}
int main(int argc,char **argv){
    check(argc==4,"field n rank");
    int n=std::stoi(argv[2]),rank=std::stoi(argv[3]);
    check((n==8 || n==24) && (rank==32 || rank==64),"shape");
    libraries();
    size_t stride=size_t(2)*n*n*n*n*24;
    auto op=cpu_new(argv[1],n,-0.33);
    Buffer b(stride*16,true),x(stride*16,true);
    {
        DeviceEngine gpu(op,12);
        Telemetry metrics{};
        auto run=[&](const char *name,bool candidate){
            auto start=Clock::now();
            int mv=0,rst=0,changes=0,calls=0;
            double worst=NAN,inner=0,stages[9]={};
            int rc=batch(gpu.ctx,12,b.p,x.p,&worst,&mv,&rst,&inner,stages,&changes,false);
            double wall=elapsed(start),proj=candidate?shad_time(&calls):0;
            std::cout<<std::setprecision(12)<<"RUN "<<name<<" rank="<<rank<<" mv="<<mv
                     <<" rst="<<rst<<" rc="<<rc<<" switched="<<changes<<" worst="<<worst
                     <<" delivery_ms="<<wall/16<<" projection_ms="<<proj/16
                     <<" calls="<<calls<<std::endl;
            bool valid=!rc && good(worst) && mv>0 && rst>0 && !changes;
            if(valid){
                std::ostringstream rec;
                try { verify(op,stride,x,b,n==8,rec); }
                catch(const std::exception&){valid=false;}
            }
            if(!candidate) check(valid,"invalid baseline");
            if(!candidate) return true;
            metrics.projection=proj/16;
            return shad_accept(-0.33,rank,mv,valid && calls>0,metrics);
        };
        source(op,b,"SHAD-A",7);
        auto first=fingerprints(b.p,stride);
        std::cout<<"TRAIN "<<batch_hash(first)<<std::endl;
        check(!shad_begin(gpu.ctx),"capture");
        run("training",false);
        check(first==fingerprints(b.p,stride),"training input changed");
        bool ready=prepare(rank,metrics)==0;
        source(op,b,"SHAD-B",15);
        auto hashes=fingerprints(b.p,stride);
        check(first!=hashes,"reused input");
        std::cout<<"TEST "<<batch_hash(hashes)<<std::endl;
        bool accepted=ready && run("projected",true);
        check(hashes==fingerprints(b.p,stride),"candidate input changed");
        if(n==8 && ready){
            double err=shad_probe();
            std::cout<<"PROBE "<<err<<std::endl;
            check(!metrics.dropped && std::isfinite(err) && err<1e-4,"projector identity");
            b.zero();
            int mv=-1,rst=-1,changes=-1;
            double worst=NAN,inner=0,stages[9]={};
            int rc=batch(gpu.ctx,12,b.p,x.p,&worst,&mv,&rst,&inner,stages,&changes,false);
            check(!rc && !mv && !changes && worst==0,"zero source");
            check(std::all_of(x.p,x.p+x.count,[](double v){return v==0;}),"nonzero output");
            std::cout<<"ZERO PASS"<<std::endl;
            source(op,b,"SHAD-B",15);
        }
        shad_end();
        check(hashes==fingerprints(b.p,stride),"candidate input changed");
        run(accepted?"control":"fallback-control",false);
        check(hashes==fingerprints(b.p,stride),"control input changed");
        std::cout<<"DECISION ready="<<ready<<" fallback="<<!accepted<<" accepted="<<accepted<<std::endl;
    }
    cpu_free(op);
}
