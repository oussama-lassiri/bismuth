from pathlib import Path
src=Path('openQCD-2.4.3/main/bench_openblas.c')
s=src.read_text()
assert s.count('         dfl_modes2(ifail0,status);')==1
s=s.replace('         dfl_modes2(ifail0,status);','''         double start;
         MPI_Barrier(MPI_COMM_WORLD);
         start=MPI_Wtime();
         dfl_modes2(ifail0,status);
         MPI_Barrier(MPI_COMM_WORLD);
         if (my_rank==0) {
            printf("Space generation sec = %.9f\\n",MPI_Wtime()-start);
            fflush(flog);
         }''')
src.write_text(s)
