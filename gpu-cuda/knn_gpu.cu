// CUDA implementations of the KNN classifier.
//
// All four kernels return exactly the same predictions as serial.cpp:
//  * the distance is computed with the same operations in the same order
//    (diff = test - train, sum += diff*diff, sqrt), using explicit round-to-nearest
//    intrinsics so the compiler cannot fuse multiply-adds (FMA) and change rounding;
//  * the k neighbors kept are the k smallest by (distance, training index), which is
//    exactly the set the serial in-place priority queue keeps (on equal distances the
//    earlier training instance wins, because the serial insertion uses a strict "<");
//  * the vote picks the most frequent class, breaking ties toward the smaller class
//    index, like the serial bincount + argmax.
//
// Versions:
//  1 global      one thread per test instance; training rows read from global memory
//                (every thread of a warp reads the same row -> broadcast through cache)
//  2 shared      as 1, but each block stages tiles of training rows in shared memory
//  3 warp        one warp per test instance; each lane scans every 32nd training row and
//                keeps a local top-k, then the 32 local lists are merged with warp shuffles
//  4 warp_shared as 3, but the block's warps share tiles of training rows in shared memory

#include "knn_gpu.h"
#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KMAX 32          // maximum k supported
#define FMAX 32          // maximum number of features (num_attributes - 1)
#define TILE_ROWS 1024   // training rows per shared-memory tile in the warp_shared kernel

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(err__), __FILE__, __LINE__);             \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

// Euclidean distance, bit-for-bit identical to the CPU distance() function
__device__ __forceinline__ float dist_row(const float* q, const float* t, int nfeat) {
    float sum = 0.0f;
    for (int f = 0; f < nfeat; f++) {
        float diff = __fsub_rn(q[f], t[f]);
        sum = __fadd_rn(sum, __fmul_rn(diff, diff));
    }
    return __fsqrt_rn(sum);
}

// Same in-place insertion as the serial code: sorted ascending, strict "<"
__device__ __forceinline__ void insert_class(float* cd, float* cc, int k, float dist, float cls) {
    for (int c = 0; c < k; c++) {
        if (dist < cd[c]) {
            for (int x = k - 2; x >= c; x--) { cd[x + 1] = cd[x]; cc[x + 1] = cc[x]; }
            cd[c] = dist;
            cc[c] = cls;
            return;
        }
    }
}

// Same insertion, but storing the training index (used by the warp kernels)
__device__ __forceinline__ void insert_index(float* cd, int* ci, int k, float dist, int idx) {
    for (int c = 0; c < k; c++) {
        if (dist < cd[c]) {
            for (int x = k - 2; x >= c; x--) { cd[x + 1] = cd[x]; ci[x + 1] = ci[x]; }
            cd[c] = dist;
            ci[c] = idx;
            return;
        }
    }
}

// Majority vote: most frequent class, ties -> smallest class index (as the serial argmax)
__device__ __forceinline__ int vote(const float* cls, int k) {
    int best_class = INT_MAX, best_count = -1;
    for (int i = 0; i < k; i++) {
        int c = (int)cls[i];
        int count = 0;
        for (int j = 0; j < k; j++) count += ((int)cls[j] == c);
        if (count > best_count || (count == best_count && c < best_class)) {
            best_count = count;
            best_class = c;
        }
    }
    return best_class;
}

// Merges the 32 per-lane sorted top-k lists of a warp into the global top-k by
// (distance, index). Lane 0 returns the predicted class; other lanes return -1.
// The caller must reach this with all 32 lanes; __syncwarp() makes the reconvergence
// explicit. GPUs with independent thread scheduling (Volta and newer) do not guarantee
// that lanes which diverged earlier are back in step, and without these barriers the
// merge returned wrong neighbors on V100/H100 with CUDA 12.9/13.2.
__device__ __forceinline__ int warp_merge_vote(const float* ld, const int* li, int k, int lane,
                                               const float* __restrict__ train, int nattr) {
    float cls[KMAX];
    int ptr = 0;
    __syncwarp();
    for (int r = 0; r < k; r++) {
        __syncwarp();
        float hd = (ptr < k) ? ld[ptr] : FLT_MAX;
        int hi = (ptr < k) ? li[ptr] : INT_MAX;
        float bd = hd;
        int bi = hi;
        // butterfly reduction: every lane ends with the minimum (distance, index) pair
        for (int off = 16; off > 0; off >>= 1) {
            float od = __shfl_xor_sync(0xffffffffu, bd, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (od < bd || (od == bd && oi < bi)) { bd = od; bi = oi; }
        }
        if (bi != INT_MAX && hi == bi) ptr++;          // indices are unique: only the owner advances
        if (lane == 0) cls[r] = (bi == INT_MAX) ? FLT_MAX : train[(size_t)bi * nattr + nattr - 1];
    }
    return (lane == 0) ? vote(cls, k) : -1;
}

// ---------------------------------------------------------------------------
// Version 1: one thread per test instance, global memory
// ---------------------------------------------------------------------------
__global__ void knn_global_kernel(const float* __restrict__ train, const float* __restrict__ test,
                                  int ntrain, int ntest, int nattr, int k, int* __restrict__ pred) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= ntest) return;
    int nfeat = nattr - 1;

    float qv[FMAX];
    for (int f = 0; f < nfeat; f++) qv[f] = test[(size_t)q * nattr + f];

    float cd[KMAX], cc[KMAX];
    for (int i = 0; i < k; i++) { cd[i] = FLT_MAX; cc[i] = FLT_MAX; }

    for (int key = 0; key < ntrain; key++) {
        const float* t = train + (size_t)key * nattr;
        float d = dist_row(qv, t, nfeat);
        if (d < cd[k - 1]) insert_class(cd, cc, k, d, t[nattr - 1]);  // quick reject, same result
    }
    pred[q] = vote(cc, k);
}

// ---------------------------------------------------------------------------
// Version 2: one thread per test instance, training tiles in shared memory
// ---------------------------------------------------------------------------
__global__ void knn_shared_kernel(const float* __restrict__ train, const float* __restrict__ test,
                                  int ntrain, int ntest, int nattr, int k, int* __restrict__ pred) {
    extern __shared__ float tile[];                      // blockDim.x rows x nattr floats
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = q < ntest;                             // inactive threads still help load tiles
    int nfeat = nattr - 1;

    float qv[FMAX];
    float cd[KMAX], cc[KMAX];
    if (active) {
        for (int f = 0; f < nfeat; f++) qv[f] = test[(size_t)q * nattr + f];
        for (int i = 0; i < k; i++) { cd[i] = FLT_MAX; cc[i] = FLT_MAX; }
    }

    for (int base = 0; base < ntrain; base += blockDim.x) {
        int rows = min((int)blockDim.x, ntrain - base);
        // coalesced cooperative load of rows*nattr consecutive floats
        for (int i = threadIdx.x; i < rows * nattr; i += blockDim.x)
            tile[i] = train[(size_t)base * nattr + i];
        __syncthreads();
        if (active) {
            for (int r = 0; r < rows; r++) {
                const float* t = tile + r * nattr;       // same address for all threads -> broadcast
                float d = dist_row(qv, t, nfeat);
                if (d < cd[k - 1]) insert_class(cd, cc, k, d, t[nattr - 1]);
            }
        }
        __syncthreads();
    }
    if (active) pred[q] = vote(cc, k);
}

// ---------------------------------------------------------------------------
// Version 3: one warp per test instance, global memory
// ---------------------------------------------------------------------------
__global__ void knn_warp_kernel(const float* __restrict__ train, const float* __restrict__ test,
                                int ntrain, int ntest, int nattr, int k, int* __restrict__ pred) {
    int lane = threadIdx.x & 31;
    int q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (q >= ntest) return;                              // the whole warp shares q, so it exits together
    int nfeat = nattr - 1;

    float qv[FMAX];
    for (int f = 0; f < nfeat; f++) qv[f] = test[(size_t)q * nattr + f];

    float ld[KMAX];
    int li[KMAX];
    for (int i = 0; i < k; i++) { ld[i] = FLT_MAX; li[i] = INT_MAX; }

    // each lane scans rows lane, lane+32, ... (increasing index, so ties stay in index order).
    // All lanes run the same number of iterations (lanes past the end skip the work), so the
    // warp leaves the loop together.
    int iters = (ntrain + 31) / 32;
    for (int it = 0; it < iters; it++) {
        int key = it * 32 + lane;
        if (key < ntrain) {
            float d = dist_row(qv, train + (size_t)key * nattr, nfeat);
            if (d < ld[k - 1]) insert_index(ld, li, k, d, key);
        }
    }
    __syncwarp();
    int p = warp_merge_vote(ld, li, k, lane, train, nattr);
    if (lane == 0) pred[q] = p;
}

// ---------------------------------------------------------------------------
// Version 4: one warp per test instance, training tiles shared by the block's warps
// ---------------------------------------------------------------------------
__global__ void knn_warp_shared_kernel(const float* __restrict__ train, const float* __restrict__ test,
                                       int ntrain, int ntest, int nattr, int k, int tileRows,
                                       int* __restrict__ pred) {
    extern __shared__ float tile[];                      // tileRows rows x nattr floats
    int lane = threadIdx.x & 31;
    int q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    bool active = q < ntest;
    int nfeat = nattr - 1;

    float qv[FMAX];
    float ld[KMAX];
    int li[KMAX];
    if (active) {
        for (int f = 0; f < nfeat; f++) qv[f] = test[(size_t)q * nattr + f];
        for (int i = 0; i < k; i++) { ld[i] = FLT_MAX; li[i] = INT_MAX; }
    }

    for (int base = 0; base < ntrain; base += tileRows) {
        int rows = min(tileRows, ntrain - base);
        for (int i = threadIdx.x; i < rows * nattr; i += blockDim.x)
            tile[i] = train[(size_t)base * nattr + i];
        __syncthreads();
        if (active) {
            int iters = (rows + 31) / 32;                // same trip count for all lanes
            for (int it = 0; it < iters; it++) {
                int r = it * 32 + lane;                  // consecutive lanes -> consecutive rows
                if (r < rows) {
                    float d = dist_row(qv, tile + r * nattr, nfeat);
                    if (d < ld[k - 1]) insert_index(ld, li, k, d, base + r);
                }
            }
        }
        __syncthreads();
    }
    if (active) {
        int p = warp_merge_vote(ld, li, k, lane, train, nattr);
        if (lane == 0) pred[q] = p;
    }
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
int knn_version_from_name(const char* name) {
    if (!strcmp(name, "global") || !strcmp(name, "1")) return KNN_GLOBAL;
    if (!strcmp(name, "shared") || !strcmp(name, "2")) return KNN_SHARED;
    if (!strcmp(name, "warp") || !strcmp(name, "3")) return KNN_WARP;
    if (!strcmp(name, "warp_shared") || !strcmp(name, "4")) return KNN_WARP_SHARED;
    return 0;
}

const char* knn_version_name(int version) {
    switch (version) {
        case KNN_GLOBAL: return "global";
        case KNN_SHARED: return "shared";
        case KNN_WARP: return "warp";
        case KNN_WARP_SHARED: return "warp_shared";
        default: return "unknown";
    }
}

int gpu_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

int gpu_init(int device, char* name_out, int name_len) {
    cudaError_t err = cudaSetDevice(device);
    if (err == cudaSuccess) err = cudaFree(0);           // forces context creation now
    if (err != cudaSuccess) {
        cudaGetLastError();                              // clear the (non-sticky) error
        return (int)err;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) { cudaGetLastError(); return (int)err; }
    if (name_out && name_len > 0) {
        strncpy(name_out, prop.name, name_len - 1);
        name_out[name_len - 1] = '\0';
    }
    return 0;
}

const char* gpu_error_string(int code) { return cudaGetErrorString((cudaError_t)code); }

void gpu_versions(int* driver, int* runtime) {
    if (driver && cudaDriverGetVersion(driver) != cudaSuccess) *driver = 0;
    if (runtime && cudaRuntimeGetVersion(runtime) != cudaSuccess) *runtime = 0;
    cudaGetLastError();
}

void knn_gpu(const float* train, int ntrain, const float* test, int ntest, int nattr, int k,
             int version, int threadsPerBlock, int* predictions, GpuTiming* timing) {
    if (k < 1 || k > KMAX) { fprintf(stderr, "k must be between 1 and %d\n", KMAX); exit(1); }
    if (nattr - 1 > FMAX) { fprintf(stderr, "at most %d features supported\n", FMAX); exit(1); }
    if (threadsPerBlock < 32 || threadsPerBlock > 1024 || threadsPerBlock % 32 != 0) {
        fprintf(stderr, "threads per block must be a multiple of 32 between 32 and 1024\n");
        exit(1);
    }
    if (ntest <= 0) { if (timing) timing->h2d_ms = timing->kernel_ms = timing->d2h_ms = 0; return; }

    size_t trainBytes = (size_t)ntrain * nattr * sizeof(float);
    size_t testBytes = (size_t)ntest * nattr * sizeof(float);
    float *d_train, *d_test;
    int* d_pred;
    CUDA_CHECK(cudaMalloc(&d_train, trainBytes));
    CUDA_CHECK(cudaMalloc(&d_test, testBytes));
    CUDA_CHECK(cudaMalloc(&d_pred, ntest * sizeof(int)));

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));

    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(d_train, train, trainBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_test, test, testBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    int tpb = threadsPerBlock;
    if (version == KNN_GLOBAL || version == KNN_SHARED) {
        int blocks = (ntest + tpb - 1) / tpb;
        if (version == KNN_GLOBAL) {
            knn_global_kernel<<<blocks, tpb>>>(d_train, d_test, ntrain, ntest, nattr, k, d_pred);
        } else {
            size_t shmem = (size_t)tpb * nattr * sizeof(float);
            knn_shared_kernel<<<blocks, tpb, shmem>>>(d_train, d_test, ntrain, ntest, nattr, k, d_pred);
        }
    } else if (version == KNN_WARP || version == KNN_WARP_SHARED) {
        long long threads = (long long)ntest * 32;
        int blocks = (int)((threads + tpb - 1) / tpb);
        if (version == KNN_WARP) {
            knn_warp_kernel<<<blocks, tpb>>>(d_train, d_test, ntrain, ntest, nattr, k, d_pred);
        } else {
            int tileRows = TILE_ROWS;
            if ((size_t)tileRows * nattr * sizeof(float) > 48 * 1024)
                tileRows = (int)(48 * 1024 / (nattr * sizeof(float)));
            size_t shmem = (size_t)tileRows * nattr * sizeof(float);
            knn_warp_shared_kernel<<<blocks, tpb, shmem>>>(d_train, d_test, ntrain, ntest, nattr, k,
                                                           tileRows, d_pred);
        }
    } else {
        fprintf(stderr, "unknown kernel version %d\n", version);
        exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));

    CUDA_CHECK(cudaMemcpy(predictions, d_pred, ntest * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    if (timing) {
        float a, b, c;
        CUDA_CHECK(cudaEventElapsedTime(&a, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&b, e1, e2));
        CUDA_CHECK(cudaEventElapsedTime(&c, e2, e3));
        timing->h2d_ms = a;
        timing->kernel_ms = b;
        timing->d2h_ms = c;
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
    cudaEventDestroy(e3);
    CUDA_CHECK(cudaFree(d_train));
    CUDA_CHECK(cudaFree(d_test));
    CUDA_CHECK(cudaFree(d_pred));
}
