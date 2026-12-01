#!/bin/bash
# Quick correctness check of all 4 kernels on this node's GPU: builds knn_cuda and compares its
# predictions with the serial algorithm for every dataset and three block sizes.
# Run on a GPU node, e.g.:  srun -p gpu-v100 --gres=gpu:1 -t 15 bash scripts/check_kernels.sh
SRC=$HOME/KNN_CUDA
D=$SRC/datasets
W=$SRC/build/check_${SLURM_JOB_ID:-$$}
mkdir -p $W && cp $SRC/*.cpp $SRC/*.cu $SRC/*.h $SRC/Makefile $W/ && cp -r $SRC/libarff $W/ && cd $W
source $SRC/scripts/setup_cuda_env.sh
make knn_cuda ARCH="$ARCH" > build.log 2>&1 || { echo "BUILD FAILED"; tail -8 build.log; exit 1; }

bad=0
for d in small medium large; do
    for v in global shared warp warp_shared; do
        line="$d $v:"
        for t in 32 256 1024; do
            r=$(./knn_cuda $D/$d-train.arff $D/$d-test.arff 3 $v $t verify 2>&1 | grep -oE "VERIFY: [0-9]+" | grep -oE "[0-9]+")
            [ "$r" = "0" ] || bad=$((bad + 1))
            line="$line  tpb $t -> ${r:-ERROR} mismatches"
        done
        echo "$line"
    done
done
if [ $bad -eq 0 ]; then echo "ALL CORRECT"; else echo "PROBLEMS: $bad"; fi
