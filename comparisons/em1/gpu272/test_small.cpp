#include "small.hpp"
#include <cstdio>

int main(){
    Mat x,r,g(256);
    need(whiten(g,x,r)==0,"zero source");
    g[0]=g[1]=g[16]=g[17]=1.;
    g[34]=1.e-16;
    need(whiten(g,x,r)==1,"dependent lanes and small singular direction");
    need(std::abs(r[0]-r[16])<1e-14,"both identical lanes retained");
    Mat a(64*64),id(a.size());
    for(int i=0;i<64;i++)id[i*65]=1.;
    a=id;
    a[0]=1e-8;
    a[65]=0.;
    int k=0;
    auto inv=lsq(a,id,64,64,64,1e-6,&k);
    auto p=mul(a,inv,64,64,64);
    need(k==62 && std::abs(p[0])+std::abs(p[65])<1e-14,"truncation");
    auto q=mul(p,p,64,64,64);
    for(int i=0;i<64*64;i++)need(std::abs(p[i]-q[i])<1e-14,"projector");
    Mat h(176*160);
    for(int i=0;i<160;i++)h[i*177]=Z(i+1,0.2);
    auto basis=harmonic(h);
    for(int j=0;j<64;j++)need(std::abs(std::abs(basis[j*161])-1.)<1e-10,"harmonic vector");
    puts("PASS zero / duplicate / truncated modes / harmonic roots");
}
