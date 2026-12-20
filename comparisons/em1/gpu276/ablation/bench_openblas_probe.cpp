// Fixed 16-RHS mixed panel. All packing, trace printing and CPU checks outside batch().
#include "gpu_engine.hpp"
#include "library_check.hpp"
#include "check_slice.hpp"
#include <dlfcn.h>

static void sources(Buffer &b, int n, int tile, int spin) {
    const size_t v = n*n*n, stride = 2*n*v*24;
    int time = tile ? 2*n-1 : n;
    std::ifstream modes("ab-bin/modes"+std::to_string(n), std::ios::binary);
    std::ifstream basis("basis"+std::to_string(n),std::ios::binary);
    std::vector<double> vec(6*v);
    size_t bytes=vec.size()*sizeof(double);
    modes.seekg(tile*8*bytes);
    basis.seekg(time*200*bytes);
    b.zero();
    for (int j=0;j<16;++j) {
        check(bool((j<8 ? modes : basis).read((char*)vec.data(),bytes)), "source read");
        for (size_t i=0;i<v;++i)
            std::copy_n(&vec[i*6],6,b.p+j*stride+24*site_of(n,time,i)+6*spin);
    }
}

int main(int argc, char **argv) {
    check(argc==5,"n mass engine round");
    libraries();
    int n=std::stoi(argv[1]), round=std::stoi(argv[4]);
    string mass=argv[2], engine=argv[3];
    check((n==8 || n==24) && round>=0 && round<3 && (mass=="light" || mass=="charm"),"args");
    bool replay=engine=="probe";
    auto reset=(void(*)(void*,bool))dlsym(RTLD_DEFAULT,"replay_boundary");
    auto config=(void(*)(void*,int,int))dlsym(RTLD_DEFAULT,"configure");
    auto dump=(void(*)(void*))dlsym(RTLD_DEFAULT,"dump_groups");
    check((replay && config && dump && reset) || (engine=="duet" && !reset && !config && !dump)
          || (engine=="replay" && reset && !config && !dump),"wrong engine");
    size_t stride=size_t(2)*n*n*n*n*24;
    void *op=cpu_new(n==8?"0x526600":"0x526601",n,mass=="light"?-0.33:0.15);
    {
        DeviceEngine gpu(op,mass=="light"?12:6);
        Buffer b(stride*16,true),x(stride*16,true);
        sources(b,n,0,3);
        gpu.solve(b.p,x.p);
        std::vector<std::pair<int,int>> arms;
        if (replay) {
            for (int teacher:{-1,0,7,8})
                for (int span:{0,20,40,80}) arms.emplace_back(teacher,span);
            arms.emplace_back(-2,40); // GMRES vs BiCGStab at fixed LapH0/40
            if (round==1) std::reverse(arms.begin(),arms.end());
            if (round==2) std::rotate(arms.begin(),arms.begin()+7,arms.end());
        } else arms.emplace_back(-1,0);
        std::cout << std::setprecision(17);
        for (auto [teacher,span]:arms) {
            if (config) config(gpu.ctx,teacher,span);
            else if (reset) reset(gpu.ctx,true);
            for (int tile:{0,1}) {
                sources(b,n,tile,round);
                auto digest=batch_hash(fingerprints(b.p,stride));
                std::cout << "TILE " << n << " " << mass << " " << round << " " << engine
                          << " " << teacher << " " << span << " " << tile << " " << digest << std::endl;
                int mv=0,rst=0,changes=0;
                double worst=NAN,inner=NAN,parts[9]{};
                auto start=Clock::now();
                int rc=batch(gpu.ctx,gpu.degree,b.p,x.p,&worst,&mv,&rst,&inner,parts,&changes,false);
                double ms=elapsed(start);
                if (dump) dump(gpu.ctx);
                else if (reset) reset(gpu.ctx,false);
                if (rc || changes) {
                    std::cout << "REJECT rc=" << rc << " changes=" << changes << std::endl;
                    check(replay && (rc==1 || rc==-3) && !changes,"failed baseline/device");
                    break;
                }
                check(mv>0 && rst>0 && good(worst) && inner>0 && std::isfinite(inner),"bad batch");
                std::ostringstream record;
                verify(op,stride,x,b,false,record);
                std::cout << "RESULT {\"mv\":" << mv << ",\"rst\":" << rst << ",\"worst\":" << worst
                          << ",\"api\":" << ms << ",\"inner\":" << inner << record.str() << "}" << std::endl;
            }
        }
    }
    cpu_free(op);
    std::cout << "END PROBE" << std::endl;
}
