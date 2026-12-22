#define _POSIX_C_SOURCE 200809L

#include "search_engine.h"

#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

Shard search_shard(size_t rows, int ranks, int rank)
{
    const size_t base = rows / (size_t)ranks;
    const size_t remainder = rows % (size_t)ranks;
    const size_t index = (size_t)rank;
    return (Shard){
        .start = index * base + (index < remainder ? index : remainder),
        .count = base + (index < remainder)
    };
}

unsigned int search_label_mask(const char *query)
{
    unsigned int mask = 0;
    for (const char *label = query; label;) {
        const char *comma = strchr(label, ',');
        const size_t length = comma ? (size_t)(comma - label) : strlen(label);
        int bit = 0;
        while (bit < BDD_CATEGORY_COUNT &&
               (strlen(bdd_categories[bit]) != length || strncmp(label, bdd_categories[bit], length) != 0)) {
            ++bit;
        }
        if (bit == BDD_CATEGORY_COUNT) {
            return 0;
        }
        mask |= 1u << bit;
        label = comma ? comma + 1 : NULL;
    }
    return mask;
}

int search_compare(const void *left, const void *right)
{
    const Match *a = left;
    const Match *b = right;
    if (a->score != b->score) {
        return a->score > b->score ? -1 : 1;
    }
    return (a->id > b->id) - (a->id < b->id);
}

static float dot(const float *a, const float *b)
{
    float score = 0;
    for (size_t i = 0; i < FEATURE_DIM; ++i) {
        score += a[i] * b[i];
    }
    return score;
}

static void keep_match(Match *heap, size_t *size, size_t capacity, Match match)
{
    if (*size < capacity) {
        size_t i = (*size)++;
        while (i > 0) {
            const size_t parent = (i - 1) / 2;
            if (search_compare(&match, &heap[parent]) <= 0) {
                break;
            }
            heap[i] = heap[parent];
            i = parent;
        }
        heap[i] = match;
        return;
    }
    if (search_compare(&match, &heap[0]) >= 0) {
        return;
    }
    size_t i = 0;
    for (size_t child = 1; child < *size; child = 2 * i + 1) {
        if (child + 1 < *size && search_compare(&heap[child + 1], &heap[child]) > 0) {
            ++child;
        }
        if (search_compare(&match, &heap[child]) >= 0) {
            break;
        }
        heap[i] = heap[child];
        i = child;
    }
    heap[i] = match;
}

static double thread_cpu(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now) == 0) {
        return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
    }
    return 0;
}

int search_local(Shard shard, const unsigned int *labels, const float *embeddings,
                 unsigned int mask, const float *query, size_t top_k, int threads,
                 Match *results, LocalSearch *stats)
{
    float *scores = malloc((shard.count ? shard.count : 1) * sizeof(*scores));
    if (!scores) {
        return -1;
    }
    int actual_threads = 1;
    size_t batch_matches = 0;
    const double start = omp_get_wtime();
#pragma omp parallel if(threads > 1) num_threads(threads) reduction(+:batch_matches)
    {
        const int id = omp_get_thread_num();
        size_t scanned = 0;
        size_t matched = 0;
        const double wall = omp_get_wtime();
        const double cpu = thread_cpu();
#pragma omp single nowait
        actual_threads = omp_get_num_threads();
        if (query) {
#pragma omp for schedule(runtime) nowait
            for (size_t i = 0; i < shard.count; ++i) {
                scores[i] = dot(query, embeddings + i * FEATURE_DIM);
                ++scanned;
            }
            matched = scanned;
        } else {
#pragma omp for schedule(runtime) nowait
            for (size_t i = 0; i < shard.count; ++i) {
                const int found = (labels[i] & mask) == mask;
                matched += (size_t)found;
                ++scanned;
                scores[i] = found ? 0.0f : -INFINITY;
            }
        }
        stats->worker[id].seconds += omp_get_wtime() - wall;
        stats->worker[id].cpu_seconds += thread_cpu() - cpu;
        stats->worker[id].scanned += scanned;
        stats->worker[id].matched += matched;
        batch_matches += matched;
    }
    stats->scan_seconds += omp_get_wtime() - start;
    stats->threads = actual_threads;
    stats->scanned += shard.count;
    stats->matched += batch_matches;
    for (size_t i = 0; i < shard.count; ++i) {
        if (isfinite(scores[i])) {
            const float bounded = fminf(1.0f, fmaxf(-1.0f, scores[i]));
            keep_match(results, &stats->returned, top_k, (Match){(int)(shard.start + i), bounded});
        }
    }
    free(scores);
    return 0;
}
