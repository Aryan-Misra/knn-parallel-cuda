#!/bin/bash
# Diagnostic for MPI+CUDA start-up problems (not part of the experiments).
# Run on a GPU node:  srun -p gpu-v100 --gres=gpu:1 -t 10 bash scripts/athena/diag_mpi.sh
SRC=$HOME/KNN_CUDA
D=$SRC/datasets
W=$SRC/build/diag_$SLURM_JOB_ID
mkdir -p $W && cp $SRC/*.cpp $SRC/*.cu $SRC/*.h $SRC/Makefile $W/ && cp -r $SRC/libarff $W/ && cd $W
source $SRC/scripts/setup_cuda_env.sh
make knn_cuda knn_cuda_mpi ARCH="$ARCH" > build.log 2>&1 || { echo "BUILD FAILED"; tail -8 build.log; exit 1; }
ARGS="$D/small-train.arff $D/small-test.arff 3 shared 256"
show() { grep -v -E "^-+$|^$" | grep -E "Accuracy|failed|error|Error|visible|abort|could not" | head -4; }

echo "== A. environment"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
echo "== B. libraries of knn_cuda_mpi (cudart should NOT appear: it is linked statically)"
ldd ./knn_cuda_mpi | grep -i -E "cuda|mpi"
echo "== C. single-GPU program"
./knn_cuda $ARGS 2>&1 | show
echo "== D. MPI program started directly (no launcher)"
./knn_cuda_mpi $ARGS 2>&1 | show
echo "== E1. under mpirun, default MPI settings"
mpirun -np 1 ./knn_cuda_mpi $ARGS 2>&1 | show
echo "== E2. under mpirun, MPI's own GPU features switched off"
OMPI_MCA_opal_cuda_support=0 UCX_TLS=^cuda_copy,cuda_ipc,gdr_copy HWLOC_COMPONENTS=-cuda,-nvml,-opencl,-rsmi \
    mpirun -np 1 ./knn_cuda_mpi $ARGS 2>&1 | show
echo "== F. GPUs seen by an mpirun child"
mpirun -np 1 bash -c 'echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; nvidia-smi -L' 2>&1 | head -4
echo "== done"
