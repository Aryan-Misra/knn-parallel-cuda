// Single-GPU KNN driver.
//
// Usage: ./knn_cuda datasets/train.arff datasets/test.arff k version threads_per_block [verify]
//   version: global | shared | warp | warp_shared   (or 1..4)
//   verify : also runs the serial CPU algorithm and checks the predictions are identical
#include "knn_common.h"
#include "knn_gpu.h"

int main(int argc, char* argv[]) {
    if (argc != 6 && argc != 7) {
        printf("Usage: ./knn_cuda datasets/train.arff datasets/test.arff k version threads_per_block [verify]\n"
               "  version: global | shared | warp | warp_shared\n");
        exit(0);
    }

    int k = strtol(argv[3], NULL, 10);
    int version = knn_version_from_name(argv[4]);
    int tpb = strtol(argv[5], NULL, 10);
    bool verify = (argc == 7 && strcmp(argv[6], "verify") == 0);
    if (version == 0) { fprintf(stderr, "unknown version '%s'\n", argv[4]); exit(1); }

    ArffParser parserTrain(argv[1]);
    ArffParser parserTest(argv[2]);
    ArffData* train = parserTrain.parse();
    ArffData* test = parserTest.parse();

    int nattr = train->num_attributes();
    int ntrain = train->num_instances();
    int ntest = test->num_instances();
    float* train_matrix = train->get_dataset_matrix();
    float* test_matrix = test->get_dataset_matrix();
    int* predictions = (int*)malloc(ntest * sizeof(int));

    // Create the CUDA context before timing (one-time driver start-up is not part of KNN)
    char gpu_name[256];
    int err = gpu_init(0, gpu_name, sizeof(gpu_name));
    if (err) { fprintf(stderr, "cannot initialize GPU 0: %s\n", gpu_error_string(err)); exit(1); }

    GpuTiming timing;
    double start = now_ms();
    knn_gpu(train_matrix, ntrain, test_matrix, ntest, nattr, k, version, tpb, predictions, &timing);
    double end = now_ms();

    int* confusionMatrix = computeConfusionMatrix(predictions, test);
    float accuracy = computeAccuracy(confusionMatrix, test);

    printf("The %i-NN classifier for %lu test instances and %lu train instances required %.3f ms total time "
           "for CUDA-%s with %d threads per block on %s. Accuracy was %.2f%%\n",
           k, (unsigned long)ntest, (unsigned long)ntrain, end - start, knn_version_name(version), tpb,
           gpu_name, accuracy);
    printf("GPU breakdown: h2d %.3f ms, kernel %.3f ms, d2h %.3f ms\n",
           timing.h2d_ms, timing.kernel_ms, timing.d2h_ms);

    if (verify) {
        int* ref = knn_cpu(train_matrix, ntrain, test_matrix, ntest, nattr, train->num_classes(), k);
        int mismatches = 0;
        for (int i = 0; i < ntest; i++) mismatches += (ref[i] != predictions[i]);
        int* refConf = computeConfusionMatrix(ref, test);
        printf("VERIFY: %d mismatches out of %d predictions vs. serial CPU (CPU accuracy %.2f%%)\n",
               mismatches, ntest, computeAccuracy(refConf, test));
        free(ref);
        free(refConf);
    }

    free(predictions);
    free(confusionMatrix);
    free(train_matrix);
    free(test_matrix);
    return 0;
}
