# Sourced by build.sbatch and run.sbatch right after the modules are loaded.
# PLEIADES modules leave LD_LIBRARY_PATH alone. A program built with them would then load the system's
# older libstdc++ (no GLIBCXX_3.4.31, so it cannot start) and would not find cuBLAS and cuFFT.
# These are the lines the race kit uses (base/environment.sh), proven on the A100 nodes in the pilot.
cxxlib=$(g++ -print-file-name=libstdc++.so.6)
test -f "$cxxlib" || { echo "no libstdc++ beside g++"; exit 1; }
if test "$cxxlib" -ef /lib64/libstdc++.so.6; then echo "g++ is the system compiler: modules not loaded"; exit 1; fi
test -d "${EBROOTCUDA:?CUDA module not loaded}/lib64" || { echo "no CUDA libraries in $EBROOTCUDA/lib64"; exit 1; }
export LD_LIBRARY_PATH="$(dirname "$cxxlib"):$EBROOTCUDA/lib64:${LD_LIBRARY_PATH:-}"
echo "library path: $(dirname "$cxxlib") and $EBROOTCUDA/lib64"
