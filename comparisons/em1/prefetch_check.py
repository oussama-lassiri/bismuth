"""Exercise the generated host loop with immediate and delayed copies, without CUDA.
From comparisons/em1 run python3 prefetch_check.py <generated directory>.
"""
from pathlib import Path
import subprocess
import sys

out = Path(sys.argv[1]).resolve()
source = (out / 'dirac_gpu.cu').read_text()
a = source.index('        for (int i = 0; i < ctx->lt;', source.index('int dirac_gpu_distill_slice('))
b = source.index('            distill_gather_tslice_k<<<', a)
loop = source[a:b]
code = r'''
#include "schedule.hpp"
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <cstddef>
#define CK_CLEAN(call) do { call; } while (0)
int check(BasisSlots plan, int batches, bool immediate) {
    constexpr int st=1, reusable=3, ready=4, cudaMemcpyHostToDevice=5;
    const int uploads=plan.overlap()?2:0;
    struct Context { int lt; } instance{plan.count};
    auto *ctx=&instance;
    double d_v[64], h_v_all[64];
    std::fill_n(d_v,64,-1.);
    for(int t=0;t<plan.count;++t) h_v_all[t]=t;
    constexpr size_t v_slice_d=1,v_slice_bytes=8;
    double *pending=nullptr, *current=nullptr;
    int wanted=-1, copies=0;
    bool released=false, safe=false, recorded=false;
    auto cudaEventRecord=[&](int event, int stream) {
        if(event==reusable) { assert(stream==st && !released && !pending); released=true; }
        else { assert(event==ready && stream==uploads && pending && !recorded); recorded=true; }
    };
    auto cudaStreamWaitEvent=[&](int stream, int event, int flags) {
        assert(flags==0);
        if(event==reusable) { assert(stream==uploads && released); released=false; safe=true; }
        else {
            assert(event==ready && stream==st && recorded && pending==current);
            *pending=wanted; pending=nullptr; recorded=false;
        }
    };
    auto cudaMemcpyAsync=[&](double *to, double *from, size_t bytes, int kind, int stream) {
        assert(to>=d_v && to<d_v+plan.slots && from>=h_v_all && from<h_v_all+plan.count);
        assert(bytes==8 && kind==cudaMemcpyHostToDevice);
        if(stream==st) { assert(!uploads); *to=*from; }
        else {
            assert(stream==uploads && safe && !pending && current!=to);
            safe=false; pending=to; wanted=int(*from);
            if(immediate) *to=*from;
        }
        ++copies;
    };
    for(int batch=0;batch<batches;++batch) {
        if(plan.source_copy(batch)) { ++copies; d_v[0]=plan.source; }
        assert(d_v[0]==plan.source);
        bool seen[64]={};
''' + loop.replace('            if (uploads) {','            current=slot;\n            if (uploads) {') + r'''
            assert(t>=0 && t<plan.count && !seen[t]);
            assert(slot>=d_v && slot<d_v+plan.slots && *slot==t);
            seen[t]=true;
        }
        assert(!pending && !recorded && !released && !safe);
    }
    int misses=plan.slots==1 && plan.count>1 ? plan.count : plan.count-plan.slots;
    assert(copies==plan.count+(batches-1)*misses);
    return copies;
}
int main() {
    int cases=0;
    for(int n=1;n<=64;++n) for(int s=0;s<n;++s)
        for(int slots=1;slots<=n;++slots) for(bool now:{false,true}) {
            check({n,s,slots},5,now);
            ++cases;
        }
    std::printf("schedules=%d copies48=%d\n",cases,check({48,16,4},50,false));
}
'''
(out / 'ordering.cpp').write_text(code)
# Compile the existing scatter checks beside the generated headers as well.
(out / 'scatter.cpp').write_bytes(Path('groups.cpp').read_bytes())
for name in ['ordering', 'scatter']:
    target = out / name
    target.mkdir()
    exe = target / 'bench_openblas'
    subprocess.run(['g++', '-std=c++14', '-O2', '-Wall', '-Wextra', '-Werror', '-pedantic',
                    str(out / (name + '.cpp')), '-o', str(exe)], check=True)
    subprocess.run([exe], check=True)
