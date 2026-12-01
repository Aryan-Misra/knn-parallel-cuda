#!/bin/bash
# Slurm job for the pthreads or OpenMP version on athena.hprc.vcu.edu.
# Submitted by submit_all.sh as:
#   sbatch --cpus-per-task=<N> threads.slurm <threaded|openmp> <dataset> <N>
#
#SBATCH --job-name=knn-threads
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

VERSION=$1     # threaded | openmp
DATASET=$2     # small | medium | large
WORKERS=$3     # number of threads
K=3
REPS=3

# Athena compiler environment (provides the libstdc++ the binaries were built against)
module load gcc/10.5.0

cd $SLURM_SUBMIT_DIR

TRAIN=datasets/${DATASET}-train.arff
TEST=datasets/${DATASET}-test.arff

export OMP_NUM_THREADS=$WORKERS

for rep in $(seq 1 $REPS); do
    echo "RUN version=$VERSION dataset=$DATASET workers=$WORKERS rep=$rep"
    ./$VERSION $TRAIN $TEST $K $WORKERS
done
