// Shared host-side helpers for the CUDA KNN programs (cuda_main.cpp, cuda_mpi.cpp):
// timing, accuracy, and a CPU reference KNN identical to serial.cpp, used by the
// "verify" mode to check that the GPU predictions match the serial ones exactly.
#ifndef KNN_COMMON_H
#define KNN_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <chrono>
#include "libarff/arff_parser.h"
#include "libarff/arff_data.h"

// Wall-clock time in milliseconds (portable; the templates used clock_gettime)
static inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static inline int* computeConfusionMatrix(int* predictions, ArffData* dataset) {
    int c = dataset->num_classes();
    int* confusionMatrix = (int*)calloc(c * c, sizeof(int));
    for (int i = 0; i < dataset->num_instances(); i++) {
        int trueClass = dataset->get_instance(i)->get(dataset->num_attributes() - 1)->operator int32();
        int predictedClass = predictions[i];
        confusionMatrix[trueClass * c + predictedClass]++;
    }
    return confusionMatrix;
}

static inline float computeAccuracy(int* confusionMatrix, ArffData* dataset) {
    int c = dataset->num_classes();
    int successful = 0;
    for (int i = 0; i < c; i++) successful += confusionMatrix[i * c + i];
    return 100 * successful / (float)dataset->num_instances();
}

// ---------------------------------------------------------------------------
// CPU reference: the exact algorithm of serial.cpp (used only by "verify" mode)
// ---------------------------------------------------------------------------
static inline float distance_cpu(const float* instance_A, const float* instance_B, int num_attributes) {
    float sum = 0;
    for (int i = 0; i < num_attributes - 1; i++) {
        float diff = instance_A[i] - instance_B[i];
        sum += diff * diff;
    }
    return sqrtf(sum);
}

static inline int* knn_cpu(const float* train_matrix, int train_num_instances,
                           const float* test_matrix, int test_num_instances,
                           int num_attributes, int num_classes, int k) {
    int* predictions = (int*)malloc(test_num_instances * sizeof(int));
    float* candidates = (float*)calloc(k * 2, sizeof(float));
    int* classCounts = (int*)calloc(num_classes, sizeof(int));
    for (int i = 0; i < 2 * k; i++) candidates[i] = FLT_MAX;

    for (int queryIndex = 0; queryIndex < test_num_instances; queryIndex++) {
        for (int keyIndex = 0; keyIndex < train_num_instances; keyIndex++) {
            float dist = distance_cpu(&test_matrix[queryIndex * num_attributes],
                                      &train_matrix[keyIndex * num_attributes], num_attributes);
            for (int c = 0; c < k; c++) {
                if (dist < candidates[2 * c]) {
                    for (int x = k - 2; x >= c; x--) {
                        candidates[2 * x + 2] = candidates[2 * x];
                        candidates[2 * x + 3] = candidates[2 * x + 1];
                    }
                    candidates[2 * c] = dist;
                    candidates[2 * c + 1] = train_matrix[keyIndex * num_attributes + num_attributes - 1];
                    break;
                }
            }
        }
        for (int i = 0; i < k; i++) classCounts[(int)candidates[2 * i + 1]] += 1;
        int max_value = -1, max_class = 0;
        for (int i = 0; i < num_classes; i++) {
            if (classCounts[i] > max_value) { max_value = classCounts[i]; max_class = i; }
        }
        predictions[queryIndex] = max_class;
        for (int i = 0; i < 2 * k; i++) candidates[i] = FLT_MAX;
        memset(classCounts, 0, num_classes * sizeof(int));
    }
    free(candidates);
    free(classCounts);
    return predictions;
}

#endif
