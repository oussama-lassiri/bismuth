"""Small test driver adaptation. Feed the original source columns to ms4 outside its solve timer."""
from pathlib import Path
import re
root=Path('openQCD-2.4.3')
header=root/'include/global.h'
s=header.read_text()
for i,(r,l) in enumerate(zip((4,1,1,1),(12,24,24,24))):
    for name,value in [('NPROC'+str(i),r),('L'+str(i),l),('L'+str(i)+'_TRD',l)]:
        s,n=re.subn('^#define '+name+r' \d+$',f'#define {name} {value}',s,flags=re.M)
        assert n==1
header.write_text(s)
src=(root/'main/ms4.c').read_text()
a=src.index('static void random_source')
b=src.index('static void solve_dirac',a)
src=src[:a]+'''static void matched_source(int column,spinor_dble *eta)
{
   FILE *f;
   int t,ix;
   su3_vector_dble *slice;
   t=x0-L0*cpr[0];
   set_sd2zero(VOLUME,0,eta);
   if (t<0 || t>=L0) return;
   slice=malloc(L1*L2*L3*sizeof(*slice));
   f=fopen("rhs.bin","rb");
   error_loc(f==NULL || slice==NULL,1,"matched_source","Missing input or storage");
   error_loc(fseek(f,(long)column*L1*L2*L3*sizeof(*slice),SEEK_SET)!=0 ||
             fread(slice,sizeof(*slice),L1*L2*L3,f)!=L1*L2*L3,1,"matched_source","Bad RHS");
   fclose(f);
   for (ix=0;ix<L1*L2*L3;ix++)
      eta[ipt[t*L1*L2*L3+ix]].c1=slice[ix];
   free(slice);
}


'''+src[b:]
assert src.count('random_source(eta);')==1
(root/'main/bench_openblas.c').write_text(src.replace('random_source(eta);','matched_source(isrc,eta);'))
