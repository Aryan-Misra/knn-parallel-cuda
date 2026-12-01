# Assignment 2: KNN on the GPU with CUDA

## Files

| File | What it is |
|---|---|
| `knn_gpu.cu` | The four CUDA kernels and the host function that runs them (`knn_gpu`) |
| `knn_gpu.h` | Plain C++ interface to `knn_gpu.cu` (so MPI code compiled by `mpicxx` can call it) |
| `cuda_main.cpp` | Single-GPU program `knn_cuda` |
| `cuda_mpi.cpp` | Multi-GPU program `knn_cuda_mpi` (MPI, one rank per GPU) |
| `knn_common.h` | Timing, accuracy, and a CPU copy of the serial algorithm used by `verify` |
| `serial.cpp`, `threaded.cpp`, `openmp.cpp`, `mpi.cpp` | CPU versions from Assignment 1 (unchanged) |
| `results_cpu_assignment1.csv` | Assignment 1 CPU results on Athena, used for the CPU vs. GPU comparison |
| `scripts/` | Run scripts for maple and Athena (Slurm), and the results parser |

## The four kernel versions

All versions give exactly the same predictions (and accuracy) as `serial.cpp`. The
distance is computed with the same operations in the same order, using round-to-nearest
intrinsics and `-fmad=false` so no fused multiply-add changes the rounding. Ties between
equal distances are broken by training index, as in the serial code.

| Version | Parallelization | Memory |
|---|---|---|
| `global` | one thread per test instance | training rows read from global memory (all threads of a warp read the same row, a cache broadcast) |
| `shared` | one thread per test instance | each block copies tiles of training rows into shared memory and all its threads reuse them |
| `warp` | one warp (32 threads) per test instance; each lane scans every 32nd training row and keeps its own top-k, then the 32 lists are merged with warp shuffles | global memory |
| `warp_shared` | one warp per test instance, as `warp` | all warps of a block share tiles of 1024 training rows in shared memory |

## Build

```bash
make cpu                      # serial, serial_O3, threaded, openmp, mpi
make gpu ARCH=-arch=sm_70     # knn_cuda and knn_cuda_mpi for the GPU's compute capability
```

## Run

```bash
./knn_cuda datasets/large-train.arff datasets/large-test.arff 3 warp_shared 1024
./knn_cuda datasets/large-train.arff datasets/large-test.arff 3 shared 256 verify   # also checks vs. serial
mpirun -np 2 ./knn_cuda_mpi datasets/large-train.arff datasets/large-test.arff 3 warp_shared 1024
```

Arguments: train file, test file, k, kernel version (`global`, `shared`, `warp`,
`warp_shared`), threads per block (multiple of 32, up to 1024).

## Experiments

Both machines expose their GPUs only through Slurm, so both use the same job scripts:

* `scripts/athena/gpu_sweep.slurm`: correctness checks, serial references, and the
  4 kernels x 6 block sizes x 3 datasets x 3 repetitions
* `scripts/athena/gpu_mpi.slurm`: the multi-GPU version on the GPUs given to the job
* Athena: `bash scripts/athena/submit_all.sh` (1, 2, ... GPUs on one node, and across nodes)
* maple: `bash scripts/maple/submit_maple.sh` (maple has a single GTX 1080 Ti)
* Parse logs: `python3 scripts/parse_results.py <log> <csv>`
* Build the report from the logs:

```bash
python3 scripts/parse_results.py athena_gpu_run.log results_athena_gpu.csv
python3 scripts/parse_results.py maple_gpu_run.log results_maple_gpu.csv
python3 scripts/make_figures.py results_athena_gpu.csv results_maple_gpu.csv
python3 scripts/make_excel.py KNN_CUDA_Report.xlsx results_athena_gpu.csv results_maple_gpu.csv
python3 scripts/verify_excel.py KNN_CUDA_Report.xlsx
python3 scripts/make_report.py KNN_CUDA_Report.docx results_athena_gpu.csv results_maple_gpu.csv
```

## Results

| File | What it is |
|---|---|
| `KNN_CUDA_Report.xlsx` | Excel report: summary, methodology, CPU vs. GPU, kernel sweep, best configurations, multi-GPU, correctness checks, figures, and every run |
| `KNN_CUDA_Report.docx` | Written report (methodology, results, discussion) |
| `athena_gpu_run.log`, `maple_gpu_run.log` | Raw output of every Slurm job |
| `results_*_gpu.csv`, `results_*_gpu_verify.csv` | Parsed runs and prediction-by-prediction correctness checks |
| `figures/` | Figures used in both reports |
