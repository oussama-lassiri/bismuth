"""Generate a second comparison derivative from the pinned CUDA schedule trial."""
from pathlib import Path
import subprocess,sys,shutil
out=Path(sys.argv[2])
subprocess.run([sys.executable,'gpu_trial.py',sys.argv[1],str(out)],check=True)
shutil.copyfile('projection_group.hpp',out/'projection_group.hpp')
p=out/'dirac_gpu.cu'
s=p.read_text()
a=s.index('int dirac_gpu_distill_slice(')
b=s.index('\n}',a)
part=s[a:b]
def change(x,y):
    global part
    assert part.count(x)==1,x
    part=part.replace(x,y)
change('*h_proj = (double*)malloc(proj_bytes);\n    if (!h_proj) return -2;', '*h_proj = nullptr;\n    int group_limit = 0;')
change('    CK_CLEAN(cudaMalloc(&d_proj, proj_bytes));','''    // These are separate allocations from x, the gather scratch and V.
    // The full solve has finished its residual check before projection,
    // and each batch drains the same stream before using the workspace again.
    d_proj = ctx->ws_r64;
    h_proj = ctx->ws_h_pin;
    group_limit = ProjectionGroup::capacity(ctx->lt, (size_t)ctx->half_vol*24*ctx->ws_R*8, proj_bytes);
    if (!group_limit || !d_proj || !h_proj) { rc=-2; goto cleanup; }''')
change('        for (int i = 0; i < ctx->lt; ++i) {','''        ProjectionGroup group{ctx->lt,n_ev,b_cur,group_limit};
        for (int i = 0; i < ctx->lt; ++i) {''')
change('(cuDoubleComplex*)d_proj, n_ev)', '(cuDoubleComplex*)(d_proj+group.offset(i)), n_ev)')
i=part.index('            CK_CLEAN(cudaMemcpyAsync(h_proj')
j=part.index('\n        }',i)
part=part[:i]+'''            if (int rows = group.flush(i)) {
                CK_CLEAN(cudaMemcpyAsync(h_proj, d_proj, group.doubles()*rows*8, cudaMemcpyDeviceToHost, st));
                CK_CLEAN(cudaStreamSynchronize(st));
                group.scatter(plan,batch,r0,i,h_proj,h_taus);
            }'''+part[j:]
change('cudaFree(d_v); cudaFree(d_proj); free(h_proj);','cudaFree(d_v); // projection buffers belong to the solver context')
assert 'cudaFree(d_proj)' not in part and 'free(h_proj)' not in part
p.write_text('#include "projection_group.hpp"\n'+s[:a]+part+s[b:])
