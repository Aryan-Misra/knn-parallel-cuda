# Parallel K-Nearest Neighbors: CPU (OpenMP/MPI) and GPU (CUDA, multi-GPU MPI)

- **`cpu-openmp-mpi/`:** serial, OpenMP and MPI KNN. Benchmarked on the VCU maple and Athena clusters.
- **`gpu-cuda/`:** four CUDA kernels:
  - global memory
  - shared memory
  - warp-level
  - warp + shared memory

  Also includes multi-GPU and multi-node runs with MPI, Slurm scripts, and scripts that parse the results and make the figures. Benchmarked on A100, H100 and V100S GPUs.

Every parallel version was checked to give results identical to the serial version.

Built for a graduate high-performance computing course at VCU (Fall 2026).

## Third-party code

`libarff/` (in both folders) is a third-party ARFF file parser included unmodified to read the datasets. It is not my code.
