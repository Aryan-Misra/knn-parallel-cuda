#!/bin/bash
# Sourced by the run scripts. Makes gcc, MPI and nvcc available and sets ARCH to the
# compute capability of the GPU on this node (so the code is compiled for that GPU).

module load gcc/10.5.0 2>/dev/null
# Open MPI: Athena's CPU nodes have 4.1.8 and its GPU nodes 4.1.6 (maple already has mpicxx on PATH)
if ! command -v mpicxx >/dev/null 2>&1; then
    for m in mpi/openmpi-4.1.8 mpi/openmpi-4.1.6; do
        module load $m 2>/dev/null && command -v mpicxx >/dev/null 2>&1 && break
    done
fi

# nvcc: try modules first, then the usual install locations
if ! command -v nvcc >/dev/null 2>&1; then
    for m in cuda cuda/12 cuda/11 nvhpc; do
        module load $m 2>/dev/null && command -v nvcc >/dev/null 2>&1 && break
    done
fi
if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda /usr/local/cuda-*; do
        if [ -x "$d/bin/nvcc" ]; then
            export PATH="$d/bin:$PATH"
            export LD_LIBRARY_PATH="$d/lib64:$LD_LIBRARY_PATH"
            break
        fi
    done
fi

# compute capability of GPU 0, e.g. "7.0" -> -arch=sm_70
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
if [ -n "$CAP" ]; then
    export ARCH="-arch=sm_$CAP"
else
    export ARCH="-arch=native"
fi

echo "ENV host=$(hostname) nvcc=$(command -v nvcc) mpicxx=$(command -v mpicxx) arch=$ARCH gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
