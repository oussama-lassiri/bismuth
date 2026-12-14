"""Generate an experimental CUDA comparison file next to a disposable copy of the GPU sources."""
import hashlib
from pathlib import Path
import sys
import shutil
source=Path(sys.argv[1])
s=source.read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='0f20523143696c3f530155bb2a7612f143421fbb08e59b376b6564e38fe3e2f9'
s='''#include "schedule.hpp"
#ifndef BISMUTH_V_MIB
#define BISMUTH_V_MIB 512
#endif
'''+s
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
change('    bool cache_all = all_v_bytes <= (512ULL << 20);','''    const size_t budget = (size_t)BISMUTH_V_MIB << 20;
    int capacity = budget >= all_v_bytes ? ctx->lt : int(budget/v_slice_bytes);
    BasisSlots plan{ctx->lt,t_src,capacity > 0 ? capacity : 1};''')
a=s.index('    CK_CLEAN(cudaMalloc(&d_v, cache_all')
b=s.index('    for (int r0 =',a)
s=s[:a]+'''    CK_CLEAN(cudaMalloc(&d_proj, proj_bytes));
    {
        cudaError_t err = cudaMalloc(&d_v, v_slice_bytes * plan.slots);
        if (err == cudaErrorMemoryAllocation && plan.slots > 1) {
            cudaError_t last = cudaGetLastError();
            if (last!=cudaSuccess && last!=cudaErrorMemoryAllocation) { rc=-2; goto cleanup; }
            plan.slots=1;
            d_v=nullptr;
            CK_CLEAN(cudaMalloc(&d_v,v_slice_bytes));
        } else if (err != cudaSuccess) { rc=-2; goto cleanup; }
    }
'''+s[b:]
change('        if (!cache_all) CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all + (size_t)t_src','''        int batch = r0 / batch_R;
        if (plan.source_copy(batch)) CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all + (size_t)t_src''')
change('d_v + (cache_all ? (size_t)t_src * v_slice_d : 0)','d_v')
change(' // t_sink loop overwrote it','')
change('''        for (int t = 0; t < ctx->lt; ++t) {
            if (!cache_all) CK_CLEAN(cudaMemcpyAsync(d_v, h_v_all''','''        for (int i = 0; i < ctx->lt; ++i) {
            int t = plan.sink(i,batch);
            double *slot = d_v + (size_t)plan.position(t)*v_slice_d;
            if (plan.sink_copy(i,batch)) CK_CLEAN(cudaMemcpyAsync(slot, h_v_all''')
change('d_v + (cache_all ? (size_t)t * v_slice_d : 0)','slot')
assert 'cache_all' not in s
out=Path(sys.argv[2])
out.mkdir()
shutil.copyfile(Path(__file__).with_name('schedule.hpp'),out/'schedule.hpp')
(out/'dirac_gpu.cu').write_text(s)
