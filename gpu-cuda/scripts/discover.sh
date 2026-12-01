#!/bin/bash
# Prints what this machine offers for the CUDA assignment (GPUs, CUDA compiler,
# Slurm GPU partitions). Run it once on maple and once on athena and paste the output.
#   bash scripts/discover.sh

echo "===== host: $(hostname)"
echo "===== nvidia-smi on this node"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv 2>&1 | head -10
echo "===== nvcc"
which nvcc 2>&1; nvcc --version 2>&1 | tail -1
ls -d /usr/local/cuda* 2>&1 | head -5
echo "===== cuda modules"
module -t avail 2>&1 | grep -i -E "cuda|nvhpc" | head -20
echo "===== mpi"
which mpicxx mpirun 2>&1

if command -v sinfo >/dev/null 2>&1; then
    echo "===== GPU partitions (partition, node, GPUs, cores, state)"
    sinfo -o "%P %n %G %c %t" 2>/dev/null | grep -i -E "gpu|PARTITION" | sort -u | head -30
    echo "===== quick test on a GPU node (gives up after 5 minutes if the queue is busy)"
    timeout 300 srun -p gpu --gres=gpu:1 -t 5 bash -c '
        echo "node: $(hostname)"
        nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv
        for m in cuda cuda/12 cuda/11; do module load $m 2>/dev/null && echo "module $m loaded" && break; done
        which nvcc 2>&1; nvcc --version 2>&1 | tail -1
        ls -d /usr/local/cuda* 2>&1 | head -3
        echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"' 2>&1 | tail -20
fi
echo "===== done"
