"""One private source tree per allocation; the input solver and its data stay read-only."""

import hashlib
import os
import re
import subprocess as sp
import sys
from pathlib import Path

kit = Path(__file__).resolve().parent
arch = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
assert (
    hashlib.sha256(arch.read_bytes()).hexdigest()
    == "d7c84e41caea0282dd065bbc62626a0446fae65a1f3530ea1f1a5d75cdfe90de"
)
root = Path("openQCD-2.4.3")
assert not root.exists()
sp.run(["tar", "-xzf", str(arch)], check=True)
header = root / "include/global.h"
text = header.read_text()
proc, shape = {
    "small": ([2, 2, 2, 1], [8, 4, 4, 8]),
    "full": ([2, 2, 2, 1], [24, 12, 12, 24]),
    "cluster": ([8, 2, 2, 2], [6, 12, 12, 12]),
    # Eight processes with nearly the share each holds on the cluster (9216 sites, not 10368).
    "share": ([8, 1, 1, 1], [6, 12, 8, 16]),
}[mode]
for i in range(4):
    for name, value in [
        (f"NPROC{i}", proc[i]),
        (f"L{i}", shape[i]),
        (f"L{i}_TRD", shape[i]),
    ]:
        text, count = re.subn(
            r"^#define " + name + r" +\d+$",
            f"#define {name} {value}",
            text,
            flags=re.MULTILINE,
        )
        assert count == 1
header.write_text(text)
ms = root / "main/ms4.c"
text = ms.read_text()


def replace(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old, new)


replace(
    "      random_source(eta);",
    """      if (getenv("BI_GENERATE")!=NULL)
      {
         random_source(eta);
         save_prop(nc,nsrc+isrc,eta);
      }
      else
      {
         sprintf(cnfg_file,"inputs/%sn%d.s%d",nbase,nc,nsrc+isrc);
         import_sfld(cnfg_file,0,eta);
      }""",
)
replace(
    "         dfl_modes2(ifail0,status);",
    """         double setup;
         MPI_Barrier(MPI_COMM_WORLD);
         setup=MPI_Wtime();
         dfl_modes2(ifail0,status);
         MPI_Barrier(MPI_COMM_WORLD);
         setup=MPI_Wtime()-setup;
         if (my_rank==0)
            printf("BI_SETUP %.9f\\n",setup);""",
)
replace(
    "         print_stat(status);",
    """         print_stat(status);
         printf("BI_SOLVE %.9f\\n",wt[0]);""",
)
replace(
    "      propagator(nc,status,wt);",
    r"""      propagator(nc,status,wt);
      {
         struct rusage usage;
         long peak,total;
         peak=(getrusage(RUSAGE_SELF,&usage)==0)?usage.ru_maxrss:0;
         MPI_Reduce(&peak,&total,1,MPI_LONG,MPI_SUM,0,MPI_COMM_WORLD);
         if (my_rank==0)
            printf("BI_PEAK_SUM_KIB %ld\n",total);
      }""",
)
# Untimed, independent operator check of delivered Bismuth files only.
replace('#include "dirac.h"', '#include "dirac.h"\n#include "sw_term.h"')
replace(
    "      solve_dirac(eta,psi,status);",
    r"""      if (getenv("CHECK_DELIVERED")!=NULL)
      {
         double ref2,rel;
         qflt norm;
         spinor_dble **tmp;
         tmp=reserve_wsd(1);
         sprintf(cnfg_file,"inputs/%sn%d.s%d",nbase,nc,isrc);
         import_sfld(cnfg_file,0,psi);
         if (isrc==0)
            sw_term(NO_PTS);
         Dw_dble(mus,psi,tmp[0]);
         norm=norm_square_dble(VOLUME_TRD,3,eta);
         ref2=norm.q[0];
         mulr_spinor_add_dble(VOLUME_TRD,2,tmp[0],eta,-1.0);
         norm=norm_square_dble(VOLUME_TRD,3,tmp[0]);
         rel=sqrt(norm.q[0]/ref2);
         if (my_rank==0)
         {
            printf("EXTERNAL %d %.14e\n",isrc,rel);
            fflush(flog);
         }
         error(!(ref2>0.0 && rel>=0.0 && rel<=1.e-10),1,
               "independent check","solution does not meet requested accuracy");
         release_wsd();
         continue;
      }
      solve_dirac(eta,psi,status);""",
)
ms.write_text("#include <sys/resource.h>\n" + text)
with open("make.log", "w") as log:
    sp.run(
        [
            "make",
            "-C",
            str(root / "main"),
            "-j6",
            "LOGOPTION=-isystem " + os.environ["MPI_INCLUDE"],
            "ms4",
        ],
        check=True,
        stdout=log,
        stderr=sp.STDOUT,
    )
