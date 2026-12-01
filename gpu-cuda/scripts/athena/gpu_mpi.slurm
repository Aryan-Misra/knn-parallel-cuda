#!/bin/bash
# Multi-GPU experiments (MPI + CUDA, one MPI rank per GPU) on athena.hprc.vcu.edu.
# The number of nodes / GPUs is given on the sbatch command line by submit_all.sh, e.g.
#   sbatch -p <partition> -N 1 --ntasks-per-node=2 --gres=gpu:2 scripts/athena/gpu_mpi.slurm
#
#SBATCH --job-name=knn-gpu-mpi
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

SRC=$SLURM_SUBMIT_DIR
DATA=$SRC/datasets
K=3
MACHINE=${MACHINE:-athena}   # label written into the logs (maple or athena)
REPS=3
TIMEOUT=600

WORK=$SRC/build/$SLURM_JOB_ID
mkdir -p $WORK
cp $SRC/*.cpp $SRC/*.cu $SRC/*.h $SRC/Makefile $WORK/
cp -r $SRC/libarff $WORK/
cd $WORK

source $SRC/scripts/setup_cuda_env.sh
make knn_cuda_mpi ARCH="$ARCH" > build.log 2>&1 || { echo "BUILD FAILED"; cat build.log; exit 1; }

P=$SLURM_NTASKS
NODES=$SLURM_JOB_NUM_NODES

# We only exchange plain integers through MPI, so CUDA-aware MPI is not needed. Switch off the
# MPI library's own GPU probing (Open MPI CUDA support, UCX CUDA transports, hwloc GPU discovery),
# so that nothing but our ranks touches the GPUs.
export OMPI_MCA_opal_cuda_support=0
export UCX_TLS=^cuda_copy,cuda_ipc,gdr_copy
export HWLOC_COMPONENTS=-cuda,-nvml,-opencl,-rsmi
echo "COMPUTE MODE $(nvidia-smi --query-gpu=index,compute_mode --format=csv,noheader 2>/dev/null | tr '\n' ' ')"
echo "GPUS $(nvidia-smi -L 2>/dev/null | tr '\n' ';')  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "LIBS $(ldd ./knn_cuda_mpi | grep -i -E 'cuda|mpi' | tr -s ' ' | tr '\n' ';')"

# Smoke test: one process started directly (no launcher). If this fails, the problem is in
# the program or the node, not in MPI.
echo "SMOKE TEST (direct, no launcher)"
timeout 300 ./knn_cuda_mpi $DATA/small-train.arff $DATA/small-test.arff $K shared 256 2>&1 | grep -E "Accuracy|failed|error|GPU" | head -5

# Pick the first launch method that works on this cluster (checked on the small dataset)
LAUNCHERS=("mpirun -np $P" "mpirun -np $P --mca pml ob1 --mca btl self,vader,tcp" "srun --mpi=pmix -n $P" "srun --mpi=pmi2 -n $P" "srun -n $P")
LAUNCH=""
for L in "${LAUNCHERS[@]}"; do
    echo "TRY LAUNCHER: $L"
    if timeout 300 $L ./knn_cuda_mpi $DATA/small-train.arff $DATA/small-test.arff $K shared 256 > try.log 2>&1 \
        && grep -q "Accuracy was" try.log; then
        LAUNCH="$L"
        echo "LAUNCHER OK: $L"
        break
    fi
    grep -m 4 -i -E "error|abort|unavailable|failed|not found" try.log
done
if [ -z "$LAUNCH" ]; then echo "NO WORKING LAUNCHER"; echo "--- last try.log ---"; head -30 try.log; exit 1; fi
# kernel:threads-per-block configurations to scale across GPUs (the best ones from the sweep)
CONFIGS="warp_shared:1024 shared:256 warp:256"
for dataset in small medium large; do
    TRAIN=$DATA/${dataset}-train.arff
    TEST=$DATA/${dataset}-test.arff
    for cfg in $CONFIGS; do
        v=${cfg%%:*}
        tpb=${cfg##*:}
        for rep in $(seq 1 $REPS); do
            echo "RUN machine=$MACHINE version=mpi-cuda-$v dataset=$dataset workers=$P rep=$rep nodes=$NODES tpb=$tpb"
            timeout $TIMEOUT $LAUNCH ./knn_cuda_mpi $TRAIN $TEST $K $v $tpb
        done
    done
done
echo "MPI DONE"
