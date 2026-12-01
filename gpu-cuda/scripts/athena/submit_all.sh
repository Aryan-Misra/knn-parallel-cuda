#!/bin/bash
# Submits all GPU experiments on athena.hprc.vcu.edu.
# Usage (from the project folder, ~/KNN_CUDA):
#   bash scripts/athena/submit_all.sh          # everything
#   bash scripts/athena/submit_all.sh mpi      # only the multi-GPU (MPI+CUDA) jobs
#
# Athena GPU partitions (from scripts/discover.sh):
#   gpu-v100: 3 nodes x 2 Tesla V100S     gpu-a100: 2 nodes x 4 A100     gpu-h100: 4-8 H100 per node
# The generic "gpu" partition mixes all three types, so specific partitions are used to keep
# each experiment on one GPU model.
#
# Node athena522 (gpu-a100) is excluded: on it every CUDA program, including the single-GPU
# one with no MPI, fails with "CUDA-capable device(s) is/are busy or unavailable" on all of its
# GPUs (driver 13.2), while the same programs run correctly on the other GPU nodes.

MODE=${1:-all}
EXCLUDE="--exclude=athena522"
SWEEP_PARTITIONS="gpu-a100 gpu-v100 gpu-h100"   # single-GPU sweep on each GPU generation
# multi-GPU runs, as partition:nodes:GPUs-per-node (one MPI rank per GPU)
#   A100 (one usable node): 1, 2, 4 GPUs on one node
#   V100 (3 nodes x 2 GPUs): 1 and 2 GPUs on one node; 2 nodes x 1 (vs. 1 node x 2), 2 nodes x 2, 3 nodes x 2
MPI_RUNS="gpu-a100:1:1 gpu-a100:1:2 gpu-a100:1:4 gpu-v100:1:1 gpu-v100:1:2 gpu-v100:2:1 gpu-v100:2:2 gpu-v100:3:2"

mkdir -p logs

# 1. single-GPU: correctness checks + serial reference + kernel/block-size sweep
if [ "$MODE" = "all" ]; then
    for p in $SWEEP_PARTITIONS; do
        sbatch -p $p $EXCLUDE scripts/athena/gpu_sweep.slurm
    done
fi

# 2. multi-GPU
for run in $MPI_RUNS; do
    IFS=: read -r part nodes gpus <<< "$run"
    sbatch -p $part $EXCLUDE -N $nodes --ntasks-per-node=$gpus --gres=gpu:$gpus scripts/athena/gpu_mpi.slurm
done

echo "Jobs submitted. Check progress with: squeue -u \$USER"
echo "When the list is empty: cat logs/knn-*.out > athena_gpu_run.log"
