#!/bin/bash
# Runs the experiment matrix on maple.cs.vcu.edu (a shared single machine).
# Usage:  bash scripts/run_maple.sh
# Output: logs/maple_run.log  (parse it with scripts/parse_results.py)
#
# Each configuration runs 3 times so average runtimes can be computed.
#
# IMPORTANT maple notes:
#  - maple is one shared computer, not a cluster. Threads (pthreads/OpenMP)
#    scale to 128 fine, but launching 64-128 separate MPI *processes* on one
#    shared node hits the OS per-user process limit and thrashes the machine.
#    So on maple the MPI sweep is capped (MPI_MAX_PROCS); the full 1..128 MPI
#    sweep is run on Athena via Slurm, which places processes across nodes.
#  - Every run is wrapped in `timeout` so nothing can hang the machine.
#    A run that is killed by the timeout simply prints nothing and is skipped
#    by the parser.

K=3
REPS=3
THREAD_COUNTS="1 2 4 8 16 32 64 128"   # pthreads + OpenMP: full sweep
MPI_COUNTS="1 2 4 8 16"                 # MPI on maple: capped (Athena does 1..128)
TIMEOUT=120                            # seconds; safety guard per run

LOGDIR=logs
LOG=$LOGDIR/maple_run.log
mkdir -p $LOGDIR
: > $LOG   # start a fresh log

make all || exit 1

for dataset in small medium large; do
    TRAIN=datasets/${dataset}-train.arff
    TEST=datasets/${dataset}-test.arff

    for rep in $(seq 1 $REPS); do
        echo "RUN version=serial dataset=$dataset workers=1 rep=$rep" | tee -a $LOG
        timeout $TIMEOUT ./serial $TRAIN $TEST $K | tee -a $LOG
    done

    for workers in $THREAD_COUNTS; do
        for rep in $(seq 1 $REPS); do
            echo "RUN version=threaded dataset=$dataset workers=$workers rep=$rep" | tee -a $LOG
            timeout $TIMEOUT ./threaded $TRAIN $TEST $K $workers | tee -a $LOG

            echo "RUN version=openmp dataset=$dataset workers=$workers rep=$rep" | tee -a $LOG
            timeout $TIMEOUT ./openmp $TRAIN $TEST $K $workers | tee -a $LOG
        done
    done

    for workers in $MPI_COUNTS; do
        for rep in $(seq 1 $REPS); do
            echo "RUN version=mpi dataset=$dataset workers=$workers rep=$rep" | tee -a $LOG
            timeout $TIMEOUT mpirun --oversubscribe -np $workers ./mpi $TRAIN $TEST $K | tee -a $LOG
        done
    done
done

echo "Done. Parse with: python3 scripts/parse_results.py logs/maple_run.log results_maple.csv"
