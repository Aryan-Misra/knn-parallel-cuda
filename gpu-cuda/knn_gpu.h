// Host-callable interface to the CUDA KNN kernels (knn_gpu.cu).
// Plain C++ types only, so it can be included from files compiled by g++/mpicxx.
#ifndef KNN_GPU_H
#define KNN_GPU_H

// Kernel versions (see knn_gpu.cu for details)
enum KnnVersion {
    KNN_GLOBAL      = 1,  // one thread per test instance, training data read from global memory
    KNN_SHARED      = 2,  // one thread per test instance, training data staged through shared memory
    KNN_WARP        = 3,  // one warp (32 threads) per test instance, warp-level top-k merge
    KNN_WARP_SHARED = 4   // one warp per test instance + training data staged through shared memory
};

struct GpuTiming {
    double h2d_ms;     // host -> device copies
    double kernel_ms;  // kernel execution
    double d2h_ms;     // device -> host copy of the predictions
};

// Returns the version id for "global", "shared", "warp", "warp_shared" (or "1".."4"); 0 if unknown
int knn_version_from_name(const char* name);
const char* knn_version_name(int version);

int gpu_device_count();
// Selects the device and forces CUDA context creation, so that one-time
// initialization cost is not counted in the timed KNN call.
// Returns 0 on success, otherwise the CUDA error code (see gpu_error_string).
int gpu_init(int device, char* name_out, int name_len);
const char* gpu_error_string(int code);
// Driver and runtime versions (e.g. 12090 = 12.9) for diagnostics
void gpu_versions(int* driver, int* runtime);

// Predicts the class of each of the ntest rows of `test` (row-major, nattr columns,
// last column = class) from the ntrain rows of `train`, with the given kernel version
// and threads per block. Results go to predictions[0..ntest-1].
void knn_gpu(const float* train, int ntrain, const float* test, int ntest, int nattr, int k,
             int version, int threadsPerBlock, int* predictions, GpuTiming* timing);

#endif
