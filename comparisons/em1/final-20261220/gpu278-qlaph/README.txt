QUDA-LapH rival kit for one A100 (PLEIADES): see QLAPH.md section "Cluster recipe" for details.
1. On the workstation: bash cluster/package.sh OUTDIR -> qlaph-cluster.tar.gz (+ .sha256). Copy to cluster.
2. Login node: tar xzf qlaph-cluster.tar.gz && cd qlaph-cluster
3. GAUGE=/path/openqcd_cfg BASIS=/path/basis24 TSRC=12,24,0 bash submit.sh
   (CPU build once, then two GPU jobs of at most 2 h; first TSRC = warm-up)
4. Results: runs-<job>/summary.csv (per source time: n_rhs, iterations, max true residual,
   src/inv/proj/write seconds, per800_noio = (src+inv+proj)*800/n_rhs, per800_wall = stamped wall
   incl. file I/O), runs-<job>/logs/<name>.log (full quda_laph output, time-stamped),
   runs-<job>/out/<first entry>/peramb.* (perambulators; tools/read_peramb.py reads them).
Variables: see header of run.sbatch. ONLY="mg-b16 bicgstab-s-b32" restricts the roster.
Memory on 40 GB: MG fits up to batch 16 (~37 GB, memory pool off = run.sbatch default); mg-b32 is
not in the roster. Basis conversion always compiles and uses tools/basis_to_qlaph.cc (byte-identical
to tools/basis_to_qlaph.py). read_peramb.py needs numpy: if the node has
none, the per-entry 'info'/'compare' lines fail harmlessly; run them later where numpy exists.
libpath.sh puts GCC's libstdc++ and the CUDA toolkit libraries on the search path for both jobs: the
PLEIADES modules do not, which is why the first cluster build (pilot, job 23675902) stopped at its
library check after compiling everything.
