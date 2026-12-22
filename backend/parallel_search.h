#ifndef VISIONX_PARALLEL_SEARCH_H
#define VISIONX_PARALLEL_SEARCH_H

#include <omp.h>

typedef enum {
    DIRECT,
    SCATTER,
    DYNAMIC
} Distribution;

typedef struct {
    const char *index;
    const char *model;
    const char *label;
    const char *image;
    const char *batch;
    const char *schedule_name;
    omp_sched_t schedule;
    Distribution distribution;
    int chunk_size;
    int threads;
    int top_k;
} SearchOptions;

int parallel_search(const SearchOptions *options, int rank, int ranks);

#endif
