LIBARFF = libarff/arff_attr.cpp libarff/arff_data.cpp libarff/arff_instance.cpp libarff/arff_lexer.cpp libarff/arff_parser.cpp libarff/arff_scanner.cpp libarff/arff_token.cpp libarff/arff_utils.cpp libarff/arff_value.cpp

# ---------------------------------------------------------------- CUDA settings
# ARCH is set by the run scripts to the GPU's compute capability (e.g. -arch=sm_70);
# -arch=native picks it automatically on CUDA >= 11.6.
NVCC ?= nvcc
ARCH ?= -arch=native
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))
# -fmad=false: no fused multiply-add, so GPU distances round exactly like the CPU ones
NVFLAGS = -O3 -std=c++14 $(ARCH) -fmad=false

# ---------------------------------------------------------------- targets
all: cpu gpu
cpu: serial serial_O3 threaded openmp mpi
gpu: knn_cuda knn_cuda_mpi

# CPU versions from Assignment 1 (built exactly as before, default optimization)
serial: serial.cpp
	g++ -std=c++11 -o serial serial.cpp -I libarff $(LIBARFF)
# Same serial code built with -O3, as a fairer optimized single-thread CPU reference
serial_O3: serial.cpp
	g++ -O3 -std=c++11 -o serial_O3 serial.cpp -I libarff $(LIBARFF)
threaded: threaded.cpp
	g++ -pthread -std=c++11 -o threaded threaded.cpp -I libarff $(LIBARFF)
openmp: openmp.cpp
	g++ -fopenmp -std=c++11 -o openmp openmp.cpp -I libarff $(LIBARFF)
mpi: mpi.cpp
	mpicxx -std=gnu++11 -o mpi mpi.cpp -I libarff $(LIBARFF)

# Single-GPU version (all four kernels, selected at run time)
knn_cuda: cuda_main.cpp knn_gpu.cu knn_gpu.h knn_common.h
	$(NVCC) $(NVFLAGS) -o knn_cuda cuda_main.cpp knn_gpu.cu -I libarff $(LIBARFF)

# Multi-GPU version: kernels compiled by nvcc, MPI driver compiled and linked by mpicxx.
# The CUDA runtime is linked statically, exactly as nvcc does for knn_cuda, so both
# programs use the same runtime regardless of LD_LIBRARY_PATH on the node.
knn_gpu.o: knn_gpu.cu knn_gpu.h
	$(NVCC) $(NVFLAGS) -c knn_gpu.cu -o knn_gpu.o
knn_cuda_mpi: cuda_mpi.cpp knn_gpu.o knn_gpu.h knn_common.h
	mpicxx -O3 -std=c++14 -o knn_cuda_mpi cuda_mpi.cpp knn_gpu.o -I libarff $(LIBARFF) \
		-L$(CUDA_HOME)/lib64 -lcudart_static -ldl -lrt -lpthread

clean:
	rm -f serial serial_O3 threaded openmp mpi knn_cuda knn_cuda_mpi knn_gpu.o

.PHONY: all cpu gpu clean
