// Multi-GPU KNN with MPI: one MPI rank per GPU.
//
// Usage: mpirun -np P ./knn_cuda_mpi datasets/train.arff datasets/test.arff k version threads_per_block
//
// Every rank parses the full datasets (shared filesystem), so no data broadcast is needed.
// The test instances are split into P contiguous chunks (same balanced split as mpi.cpp);
// each rank classifies its chunk on its own GPU with the chosen CUDA kernel, and rank 0
// gathers the predictions with MPI_Gatherv. Ranks on the same node use different GPUs
// (device = local rank modulo the number of GPUs visible on that node).
#include "knn_common.h"
#include "knn_gpu.h"
#include "mpi.h"
#ifndef _WIN32
#include <unistd.h>
#endif

// Rank of this process among the processes on the same node, from the launcher's
// environment (available before MPI_Init); -1 if the launcher does not provide it
static int local_rank_from_env() {
    const char* vars[] = {"OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID", "MV2_COMM_WORLD_LOCAL_RANK"};
    for (const char* v : vars) {
        const char* s = getenv(v);
        if (s) return atoi(s);
    }
    return -1;
}

static const char* hostname() {
    static char buf[256] = "";
    if (!buf[0]) {
#ifdef _WIN32
        const char* h = getenv("COMPUTERNAME");
        snprintf(buf, sizeof(buf), "%s", h ? h : "?");
#else
        if (gethostname(buf, sizeof(buf) - 1) != 0) snprintf(buf, sizeof(buf), "?");
#endif
    }
    return buf;
}

// Opens the preferred device, falling back to the other visible devices. Returns the
// device index that worked, or -1. Failures are reported on stderr.
static int pick_device(int preferred, int ndev, char* name, int name_len, int who) {
    for (int t = 0; t < ndev; t++) {
        int d = (preferred + t) % ndev;
        int err = gpu_init(d, name, name_len);
        if (err == 0) {
            if (t > 0) fprintf(stderr, "process %d on %s: fell back to GPU %d\n", who, hostname(), d);
            return d;
        }
        int drv = 0, rt = 0;
        gpu_versions(&drv, &rt);
        fprintf(stderr, "process %d on %s: GPU %d of %d failed: %s (CUDA_VISIBLE_DEVICES=%s, driver %d, runtime %d)\n",
                who, hostname(), d, ndev, gpu_error_string(err),
                getenv("CUDA_VISIBLE_DEVICES") ? getenv("CUDA_VISIBLE_DEVICES") : "(unset)", drv, rt);
    }
    return -1;
}

int main(int argc, char* argv[]) {
    if (argc != 6) {
        printf("Usage: mpirun -np P ./knn_cuda_mpi datasets/train.arff datasets/test.arff k version threads_per_block\n");
        exit(0);
    }

    int k = strtol(argv[3], NULL, 10);
    int version = knn_version_from_name(argv[4]);
    int tpb = strtol(argv[5], NULL, 10);
    if (version == 0) { fprintf(stderr, "unknown version '%s'\n", argv[4]); exit(1); }

    // Pick this process's GPU and create its CUDA context BEFORE MPI_Init (the recommended
    // order when MPI itself may touch the GPUs). Preferred device = local rank modulo the
    // number of visible GPUs; if that device cannot be opened, the other visible devices
    // are tried, and every failure is reported with the driver's error message.
    int ndev = gpu_device_count();
    int lrank = local_rank_from_env();
    int device = -1;
    char gpu_name[256] = "";
    if (ndev > 0 && lrank >= 0) device = pick_device(lrank % ndev, ndev, gpu_name, sizeof(gpu_name), lrank);

    int rank, nprocs;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (ndev == 0) {
        fprintf(stderr, "rank %d on %s: no CUDA device visible (CUDA_VISIBLE_DEVICES=%s)\n", rank,
                hostname(), getenv("CUDA_VISIBLE_DEVICES") ? getenv("CUDA_VISIBLE_DEVICES") : "(unset)");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (device < 0 && lrank < 0)                       // launcher gave no local rank: use the global rank
        device = pick_device(rank % ndev, ndev, gpu_name, sizeof(gpu_name), rank);
    if (device < 0) {
        fprintf(stderr, "rank %d on %s: could not open any of the %d visible GPU(s)\n", rank, hostname(), ndev);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    ArffParser parserTrain(argv[1]);
    ArffParser parserTest(argv[2]);
    ArffData* train = parserTrain.parse();
    ArffData* test = parserTest.parse();

    int nattr = train->num_attributes();
    int ntrain = train->num_instances();
    int ntest = test->num_instances();
    float* train_matrix = train->get_dataset_matrix();
    float* test_matrix = test->get_dataset_matrix();

    // Balanced contiguous split of the test instances
    int* counts = (int*)malloc(nprocs * sizeof(int));
    int* displs = (int*)malloc(nprocs * sizeof(int));
    int base = ntest / nprocs, remainder = ntest % nprocs, offset = 0;
    for (int r = 0; r < nprocs; r++) {
        counts[r] = base + (r < remainder ? 1 : 0);
        displs[r] = offset;
        offset += counts[r];
    }

    int* local_pred = (int*)malloc((counts[rank] > 0 ? counts[rank] : 1) * sizeof(int));
    int* predictions = (rank == 0) ? (int*)malloc(ntest * sizeof(int)) : NULL;

    MPI_Barrier(MPI_COMM_WORLD);                       // all GPUs ready before the clock starts
    double start = now_ms();

    GpuTiming timing;
    knn_gpu(train_matrix, ntrain, test_matrix + (size_t)displs[rank] * nattr, counts[rank], nattr, k,
            version, tpb, local_pred, &timing);
    MPI_Gatherv(local_pred, counts[rank], MPI_INT, predictions, counts, displs, MPI_INT, 0, MPI_COMM_WORLD);

    double end = now_ms();

    // Slowest rank's kernel and transfer times (the critical path)
    double mine[3] = {timing.h2d_ms, timing.kernel_ms, timing.d2h_ms}, worst[3];
    MPI_Reduce(mine, worst, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        int* confusionMatrix = computeConfusionMatrix(predictions, test);
        float accuracy = computeAccuracy(confusionMatrix, test);
        printf("The %i-NN classifier for %lu test instances and %lu train instances required %.3f ms total time "
               "for MPI+CUDA-%s with %d processes and %d threads per block (%d GPU(s) visible per node) on %s. "
               "Accuracy was %.2f%%\n",
               k, (unsigned long)ntest, (unsigned long)ntrain, end - start, knn_version_name(version), nprocs,
               tpb, ndev, gpu_name, accuracy);
        printf("GPU breakdown: h2d %.3f ms, kernel %.3f ms, d2h %.3f ms\n", worst[0], worst[1], worst[2]);
        free(confusionMatrix);
        free(predictions);
    }

    free(local_pred);
    free(counts);
    free(displs);
    free(train_matrix);
    free(test_matrix);
    MPI_Finalize();
    return 0;
}
