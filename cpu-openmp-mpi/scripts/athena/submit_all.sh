#!/bin/bash
# Submits the full experiment matrix on athena.hprc.vcu.edu.
# Usage (from the project root ~/KNN_Parallel, after `make all`):
#   bash scripts/athena/submit_all.sh
#
# Athena cpu nodes have 28 cores each, so:
#  - pthreads/OpenMP request up to a full node (28 cpus); higher thread counts
#    oversubscribe those cores (shows where shared-memory speedup plateaus).
#  - MPI "multinode" spreads processes across as many nodes as needed (the real
#    distributed-scaling result), full 1..128 sweep.
#  - MPI "1node" is only physically meaningful up to 28 processes on one 28-core
#    node, so it is submitted for those counts only.
# Each job runs its configuration 3 times. All output lands in logs/.

mkdir -p logs
CORES=28   # cores per Athena cpu node

# Serial baseline (one job per dataset, 3 reps inside)
for dataset in small medium large; do
    sbatch --job-name=knn-serial --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
        --time=01:00:00 --output=logs/serial_${dataset}_%j.out \
        --wrap="module load gcc/10.5.0; cd \$SLURM_SUBMIT_DIR; for rep in 1 2 3; do echo \"RUN version=serial dataset=$dataset workers=1 rep=\$rep\"; ./serial datasets/$dataset-train.arff datasets/$dataset-test.arff 3; done"
done

for dataset in small medium large; do
    for workers in 1 2 4 8 16 32 64 128; do
        # pthreads and OpenMP: request min(workers, node cores) cpus on one node;
        # the program still spawns `workers` threads (oversubscribing beyond 28).
        cpus=$workers
        if [ $cpus -gt $CORES ]; then cpus=$CORES; fi
        sbatch --cpus-per-task=$cpus scripts/athena/threads.slurm threaded $dataset $workers
        sbatch --cpus-per-task=$cpus scripts/athena/threads.slurm openmp   $dataset $workers

        # MPI across any number of nodes (scheduler places the ranks)
        sbatch --ntasks=$workers scripts/athena/mpi.slurm $dataset $workers multinode

        # MPI forced onto a single node: only feasible up to the node core count
        if [ $workers -le $CORES ]; then
            sbatch --nodes=1 --ntasks=$workers scripts/athena/mpi.slurm $dataset $workers 1node
        fi
    done
done

echo "All jobs submitted. Monitor with: squeue -u \$USER"
echo "When finished: cat logs/*.out > logs/athena_run.log && python3 scripts/parse_results.py logs/athena_run.log results_athena.csv"
