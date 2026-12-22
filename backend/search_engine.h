#ifndef VISIONX_SEARCH_ENGINE_H
#define VISIONX_SEARCH_ENGINE_H

#include "index_manager.h"

typedef struct {
    int id;
    float score;
} Match;

typedef struct {
    size_t scanned;
    size_t matched;
    double seconds;
    double cpu_seconds;
} ThreadSearch;

enum { SEARCH_MAX_THREADS = 256 };

typedef struct {
    int threads;
    size_t scanned;
    size_t matched;
    size_t returned;
    double scan_seconds;
    ThreadSearch worker[SEARCH_MAX_THREADS];
} LocalSearch;

Shard search_shard(size_t rows, int ranks, int rank);
unsigned int search_label_mask(const char *query);
/* Accumulate shard tasks into an initially zeroed stats record and its result heap. */
int search_local(Shard shard, const unsigned int *labels, const float *embeddings,
                 unsigned int mask, const float *query, size_t top_k, int threads,
                 Match *results, LocalSearch *stats);
int search_compare(const void *left, const void *right);

#endif
