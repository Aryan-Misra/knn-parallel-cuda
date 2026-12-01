#!/bin/bash
# Single-GPU experiments (used on athena.hprc.vcu.edu, and on maple with MACHINE=maple):
#   1. correctness check of all 4 kernels against the serial CPU algorithm
#   2. serial CPU reference times on this same node
#   3. kernel sweep: 4 kernel versions x 6 block sizes x 3 datasets x 3 repetitions
# Submitted by scripts/athena/submit_all.sh (partition given there with -p).
#
#SBATCH --job-name=knn-gpu-sweep
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

SRC=$SLURM_SUBMIT_DIR
DATA=$SRC/datasets
K=3
MACHINE=${MACHINE:-athena}   # label written into the logs (maple or athena)
REPS=3
TIMEOUT=600   # seconds; safety limit per run

# private build directory for this job (jobs never overwrite each other's binaries)
WORK=$SRC/build/$SLURM_JOB_ID
mkdir -p $WORK
cp $SRC/*.cpp $SRC/*.cu $SRC/*.h $SRC/Makefile $WORK/
cp -r $SRC/libarff $WORK/
cd $WORK

source $SRC/scripts/setup_cuda_env.sh
make serial serial_O3 knn_cuda ARCH="$ARCH" > build.log 2>&1 || { echo "BUILD FAILED"; cat build.log; exit 1; }

for dataset in small medium large; do
    TRAIN=$DATA/${dataset}-train.arff
    TEST=$DATA/${dataset}-test.arff

    # 1. correctness: GPU predictions must equal the serial predictions exactly
    for v in global shared warp warp_shared; do
        echo "VERIFYRUN machine=$MACHINE dataset=$dataset version=cuda-$v"
        timeout $TIMEOUT ./knn_cuda $TRAIN $TEST $K $v 256 verify | grep -E "VERIFY|Accuracy"
    done

    # 2. CPU single-thread references on this node
    for rep in $(seq 1 $REPS); do
        echo "RUN machine=$MACHINE version=serial dataset=$dataset workers=1 rep=$rep"
        timeout $TIMEOUT ./serial $TRAIN $TEST $K
        echo "RUN machine=$MACHINE version=serial_O3 dataset=$dataset workers=1 rep=$rep"
        timeout $TIMEOUT ./serial_O3 $TRAIN $TEST $K
    done

    # 3. kernel versions x threads per block
    for v in global shared warp warp_shared; do
        for tpb in 32 64 128 256 512 1024; do
            for rep in $(seq 1 $REPS); do
                echo "RUN machine=$MACHINE version=cuda-$v dataset=$dataset workers=$tpb rep=$rep"
                timeout $TIMEOUT ./knn_cuda $TRAIN $TEST $K $v $tpb
            done
        done
    done
done
echo "SWEEP DONE"
