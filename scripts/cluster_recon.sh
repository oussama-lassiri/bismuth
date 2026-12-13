#!/usr/bin/env bash
# PLEIADES / JUPITER cluster reconnaissance script (run on compute node via srun).
# Audits exact CPU ISA, cache hierarchy, NUMA topology, GPUs, and installed BLAS/Rust toolchains.
set -euo pipefail
echo "=== HOST & SLURM ==="
echo "host=$(hostname) kernel=$(uname -srm) arch=$(uname -m) date=$(date -Is)"
env | grep -E '^(SLURM_JOB_PARTITION|SLURM_NODELIST|SLURM_CPUS_ON_NODE|SLURM_NTASKS|CUDA_VISIBLE_DEVICES)=' || true
echo "=== CPU & ISA ==="
lscpu | grep -E 'Model name|Architecture|CPU\(s\)|Thread\(s\)|Core\(s\)|Socket\(s\)|NUMA|L1d|L2|L3|Flags' || true
if [[ -r /proc/cpuinfo ]]; then
    flags="$(grep -m1 -E '^(flags|Features)' /proc/cpuinfo || true)"
    for isa in avx2 fma avx512f avx512dq avx512bw avx512vl avx512fp16 amx_tile sve sve2 asimd; do
        grep -qw "$isa" <<< "$flags" && echo "  ISA_PRESENT: $isa"
    done
fi
echo "=== NUMA & MEMORY ==="
if command -v numactl >/dev/null 2>&1; then numactl --hardware; else ls -d /sys/devices/system/node/node* 2>/dev/null || true; fi
free -h
echo "=== GPU ==="
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv || echo "no nvidia-smi"
command -v nvcc >/dev/null 2>&1 && nvcc --version | tail -n 2 || echo "no nvcc"
echo "=== BLAS / COMPILERS ==="
for c in rustc cargo gcc g++ clang; do
    command -v "$c" >/dev/null 2>&1 && echo "  $c: $($c --version | head -n 1)" || echo "  $c: missing"
done
for p in /opt /usr/lib /usr/lib64 "${MKLROOT:-}" "${OPENBLAS_LIB_DIR:-}" "$HOME/.local"; do
    [[ -n "$p" && -d "$p" ]] && find "$p" -maxdepth 4 \( -name 'libmkl_rt.so*' -o -name 'libopenblas.so*' -o -name 'libblis.so*' \) 2>/dev/null || true
done | sort -u | awk 'NR<=20'
echo "=== RECON COMPLETE ==="
