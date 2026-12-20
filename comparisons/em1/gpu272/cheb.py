import sys
from pathlib import Path

from fit_ellipse import coeff, fit, hull

kind = sys.argv[1]
src = Path("bin/clean.inc").read_text()
q = coeff(*fit(hull()), kind)


def edit(a, b):
    global src
    if src.count(a) != 1:
        raise ValueError(a)
    src = src.replace(a, b)


key = "template <int R_TILE, typename ClT = Clover32>\n__global__ void hop_fused_mrhs_fp16_k("
table = ",\n".join("{" + ",".join(f"{v:.10e}f" for v in row) + "}" for row in q)
edit(
    key,
    """__device__ __constant__ float cheb[12][3]={"""
    + table
    + """};
__global__ void cheb_init(float *dst,const float *src,size_t n){
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) dst[i]=src[i]*cheb[0][0];
}
"""
    + key.replace("Clover32>", "Clover32,bool filter=false>"),
)
key = "const float *__restrict__ x_diag_f32, float *__restrict__ y_out_f32, int R\n) {"
edit(key, key.replace("int R", "int R,int stage=0,float *prev=nullptr"))
key = "    if (y_out_f32) {\n        float *po"
edit(
    key,
    """    if constexpr(filter){
        float sc=mode==3?1.f:y_sc[size_t(s)*R+r];
        float a=cheb[stage][0],b=cheb[stage][1],g=cheb[stage][2];
        #pragma unroll
        for(int k=0;k<24;k++){
            size_t j=(size_t(s)*24+k)*R+r;
            float old=mode==3?y_out_f32[j]:__half2float(y_out[j])*sc;
            float before=0.f;
#ifdef THREE
            if(stage>(mode==3?1:0)) before=prev[j];
            if(mode!=2) prev[j]=old;
#endif
            float extra=b*old+g*before;
            // Last hop normally produces x-Kz. Form x-(a*Kz+b*z+g*zprev).
            out[k]=mode==2?a*out[k]+(1-a)*x_diag_f32[j]-extra:a*out[k]+extra;
        }
    }
"""
    + key,
)
for mode, stage, buf in [(0, "k", "d_to"), (2, "11", "d_to"), (3, "k+1", "d_v")]:
    prefix = f"hop_fused_mrhs_fp16_k<RT><<<grd_op, blk, 0, ctx->stream>>>(ctx->half_vol, 0, {mode},"
    (line,) = [l.strip() for l in src.splitlines() if prefix in l]
    alt = line.replace("k<RT>", "k<RT,Clover16,true>").replace(", R);", f", R,{stage},{buf});")
    if mode == 2:
        alt = alt.replace("nullptr, nullptr, xin, yout", "d_hx, d_sx, xin, yout")
    edit(line, "if(cur_prec==4 && poly_length==12){" + alt + "}else{" + line + "}")
key = "cudaMemcpyAsync(d_to, d_dx, nf*4, cudaMemcpyDeviceToDevice, ctx->stream);"
edit(
    key,
    "if(cur_prec==4 && poly_length==12) cheb_init<<<(nf+255)/256,256,0,ctx->stream>>>(d_to,d_dx,nf); else "
    + key,
)
out = Path("bin", kind)
out.mkdir(exist_ok=True)
(out / "clean.inc").write_text(("#define THREE\n" if kind == "three" else "") + src)
