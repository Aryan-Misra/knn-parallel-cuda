#!/bin/bash
# Submits the GPU experiments on maple.cs.vcu.edu. maple's single GPU (GTX 1080 Ti) is only
# accessible through Slurm (partition "gpu"), so this reuses the same job scripts as Athena.
# Usage (from the project folder, ~/KNN_CUDA):   bash scripts/maple/submit_maple.sh

mkdir -p logs

# single-GPU: correctness checks + serial reference + kernel/block-size sweep
sbatch -p gpu --job-name=maple-gpu-sweep --export=ALL,MACHINE=maple scripts/athena/gpu_sweep.slurm

# MPI+CUDA with the one GPU maple has (functionality check; scaling is measured on Athena)
sbatch -p gpu -N 1 --ntasks-per-node=1 --gres=gpu:1 --job-name=maple-gpu-mpi --export=ALL,MACHINE=maple \
    scripts/athena/gpu_mpi.slurm

echo "Jobs submitted. Check progress with: squeue -u \$USER"
echo "When the list is empty: cat logs/maple-*.out > logs/maple_gpu_run.log && python3 scripts/parse_results.py logs/maple_gpu_run.log results_maple_gpu.csv"
