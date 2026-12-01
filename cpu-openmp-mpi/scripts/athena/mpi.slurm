#!/bin/bash
# Slurm job for the MPI version on athena.hprc.vcu.edu.
# Submitted by submit_all.sh as:
#   single node forced:  sbatch --nodes=1 --ntasks=<P> mpi.slurm <dataset> <P> 1node
#   any number of nodes: sbatch --ntasks=<P>            mpi.slurm <dataset> <P> multinode
#
#SBATCH --job-name=knn-mpi
#SBATCH --partition=cpu
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

DATASET=$1     # small | medium | large
WORKERS=$2     # number of MPI processes
MODE=$3        # 1node | multinode  (only used for labeling the log)
K=3
REPS=3

# Athena compiler + MPI environment
module load gcc/10.5.0
module load mpi/openmpi-4.1.8

cd $SLURM_SUBMIT_DIR

TRAIN=datasets/${DATASET}-train.arff
TEST=datasets/${DATASET}-test.arff

for rep in $(seq 1 $REPS); do
    echo "RUN version=mpi-$MODE dataset=$DATASET workers=$WORKERS rep=$rep nodes=$SLURM_JOB_NUM_NODES"
    # Inside an sbatch allocation, mpirun uses the allocated task count/placement.
    mpirun ./mpi $TRAIN $TEST $K
done
