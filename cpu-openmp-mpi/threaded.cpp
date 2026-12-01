#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <bits/stdc++.h>
#include "libarff/arff_parser.h"
#include "libarff/arff_data.h"

// Calculates the distance between two instances
float distance(float* instance_A, float* instance_B, int num_attributes) {
    float sum = 0;
    
    for (int i = 0; i < num_attributes-1; i++) {
        float diff = instance_A[i] - instance_B[i];
        sum += diff*diff;
    }
    
    return sqrt(sum);
}


// Arguments passed to each worker thread: the shared read-only dataset views,
// the [start, end) range of test instances this thread predicts, and the
// shared output array (threads write disjoint ranges, so no locking is needed).
struct ThreadArgs {
    float* train_matrix;
    float* test_matrix;
    int num_attributes;
    int num_classes;
    int train_num_instances;
    int k;
    int start;
    int end;
    int* predictions;
};

// Each thread runs the same per-query logic as the serial version, but only
// for its assigned slice of the test dataset, using thread-local candidate
// and class-count buffers.
void* KNN_worker(void* arg) {
    ThreadArgs* a = (ThreadArgs*)arg;
    int k = a->k;
    int num_attributes = a->num_attributes;

    // stores k-NN candidates for a query vector as a sorted 2d array. First element is distance, second is class.
    float* candidates = (float*)calloc(k * 2, sizeof(float));
    for (int i = 0; i < 2 * k; i++) { candidates[i] = FLT_MAX; }

    // Stores bincounts of each class over the final set of candidate NN
    int* classCounts = (int*)calloc(a->num_classes, sizeof(int));

    for (int queryIndex = a->start; queryIndex < a->end; queryIndex++) {
        for (int keyIndex = 0; keyIndex < a->train_num_instances; keyIndex++) {

            float dist = distance(&a->test_matrix[queryIndex * num_attributes], &a->train_matrix[keyIndex * num_attributes], num_attributes);

            // Add to our candidates
            for (int c = 0; c < k; c++) {
                if (dist < candidates[2 * c]) {
                    // Found a new candidate: shift previous candidates down by one
                    for (int x = k - 2; x >= c; x--) {
                        candidates[2 * x + 2] = candidates[2 * x];
                        candidates[2 * x + 3] = candidates[2 * x + 1];
                    }

                    // Set key vector as potential k NN
                    candidates[2 * c] = dist;
                    candidates[2 * c + 1] = a->train_matrix[keyIndex * num_attributes + num_attributes - 1]; // class value

                    break;
                }
            }
        }

        // Bincount the candidate labels and pick the most common
        for (int i = 0; i < k; i++) {
            classCounts[(int)candidates[2 * i + 1]] += 1;
        }

        int max_value = -1;
        int max_class = 0;
        for (int i = 0; i < a->num_classes; i++) {
            if (classCounts[i] > max_value) {
                max_value = classCounts[i];
                max_class = i;
            }
        }

        a->predictions[queryIndex] = max_class;

        // Reset arrays
        for (int i = 0; i < 2 * k; i++) { candidates[i] = FLT_MAX; }
        memset(classCounts, 0, a->num_classes * sizeof(int));
    }

    free(candidates);
    free(classCounts);

    return NULL;
}

// Implements a threaded kNN where for each candidate query an in-place priority queue is maintained to identify the nearest neighbors
int* KNN(ArffData* train, ArffData* test, int k, int num_threads) {

    int* predictions = (int*)calloc(test->num_instances(), sizeof(int));

    int test_num_instances = test->num_instances();

    pthread_t* threads = (pthread_t*)malloc(num_threads * sizeof(pthread_t));
    ThreadArgs* args = (ThreadArgs*)malloc(num_threads * sizeof(ThreadArgs));

    // Split the test instances into num_threads contiguous chunks; the first
    // (test_num_instances % num_threads) chunks get one extra instance
    int base = test_num_instances / num_threads;
    int remainder = test_num_instances % num_threads;
    int start = 0;

    for (int t = 0; t < num_threads; t++) {
        int chunk = base + (t < remainder ? 1 : 0);

        args[t].train_matrix = train->get_dataset_matrix();
        args[t].test_matrix = test->get_dataset_matrix();
        args[t].num_attributes = train->num_attributes();
        args[t].num_classes = train->num_classes();
        args[t].train_num_instances = train->num_instances();
        args[t].k = k;
        args[t].start = start;
        args[t].end = start + chunk;
        args[t].predictions = predictions;

        pthread_create(&threads[t], NULL, KNN_worker, &args[t]);

        start += chunk;
    }

    for (int t = 0; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    free(threads);
    free(args);

    return predictions;
}

int* computeConfusionMatrix(int* predictions, ArffData* dataset)
{
    int* confusionMatrix = (int*)calloc(dataset->num_classes() * dataset->num_classes(), sizeof(int)); // matrix size numberClasses x numberClasses
    
    for(int i = 0; i < dataset->num_instances(); i++) { // for each instance compare the true class and predicted class    
        int trueClass = dataset->get_instance(i)->get(dataset->num_attributes() - 1)->operator int32();
        int predictedClass = predictions[i];
        
        confusionMatrix[trueClass*dataset->num_classes() + predictedClass]++;
    }
    
    return confusionMatrix;
}

float computeAccuracy(int* confusionMatrix, ArffData* dataset)
{
    int successfulPredictions = 0;
    
    for(int i = 0; i < dataset->num_classes(); i++) {
        successfulPredictions += confusionMatrix[i*dataset->num_classes() + i]; // elements in the diagonal are correct predictions
    }
    
    return 100 * successfulPredictions / (float) dataset->num_instances();
}

int main(int argc, char *argv[])
{
    if(argc != 5)
    {
        printf("Usage: ./program datasets/train.arff datasets/test.arff k num_threads");
        exit(0);
    }

    // k value for the k-nearest neighbors
    int k = strtol(argv[3], NULL, 10);
    int num_threads = strtol(argv[4], NULL, 10);

    // Open the datasets
    ArffParser parserTrain(argv[1]);
    ArffParser parserTest(argv[2]);
    ArffData *train = parserTrain.parse();
    ArffData *test = parserTest.parse();
    
    struct timespec start, end;
    int* predictions = NULL;
    
    // Initialize time measurement
    clock_gettime(CLOCK_MONOTONIC_RAW, &start);
    
    predictions = KNN(train, test, k, num_threads);
    
    // Stop time measurement
    clock_gettime(CLOCK_MONOTONIC_RAW, &end);

    // Compute the confusion matrix
    int* confusionMatrix = computeConfusionMatrix(predictions, test);
    // Calculate the accuracy
    float accuracy = computeAccuracy(confusionMatrix, test);

    uint64_t time_difference = (1000000000L * (end.tv_sec - start.tv_sec) + end.tv_nsec - start.tv_nsec) / 1e6;

    printf("The %i-NN classifier for %lu test instances and %lu train instances required %llu ms CPU time for threaded with %d threads. Accuracy was %.2f\%\n", k, test->num_instances(), train->num_instances(), (long long unsigned int) time_difference, num_threads, accuracy);

    free(predictions);
    free(confusionMatrix);
}

/*  // Example to print the test dataset
    float* test_matrix = test->get_dataset_matrix();
    for(int i = 0; i < test->num_instances(); i++) {
        for(int j = 0; j < test->num_attributes(); j++)
            printf("%.0f, ", test_matrix[i*test->num_attributes() + j]);
        printf("\n");
    }
*/