#include "parallel_search.h"
#include "search_engine.h"

#include <inttypes.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_BATCH = 256, TASK_TAG = 21, READY_TAG = 22 };

typedef struct {
    const char *label;
    const char *image;
    int top_k;
} Query;

typedef struct {
    IndexInfo info;
    Shard shard;
    ImageMetadata *metadata;
    unsigned int *labels;
    float *vectors;
    const float *mapped;
    int rank;
    int ranks;
    double index_seconds;
    double index_mpi_seconds;
} Engine;

typedef struct {
    double prepare_seconds;
    double mpi_seconds;
    double scan_seconds;
    double search_seconds;
    double cpu_seconds;
    double engine_seconds;
} QueryTimes;

static int all_ok(int local)
{
    int ready;
    MPI_Allreduce(&local, &ready, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return ready;
}

static double max_time(double local)
{
    double maximum = 0;
    MPI_Reduce(&local, &maximum, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    return maximum;
}

static MPI_Datatype match_type(void)
{
    const int counts[] = {1, 1};
    const MPI_Aint offsets[] = {offsetof(Match, id), offsetof(Match, score)};
    const MPI_Datatype types[] = {MPI_INT, MPI_FLOAT};
    MPI_Datatype fields, result;
    MPI_Type_create_struct(2, counts, offsets, types, &fields);
    MPI_Type_create_resized(fields, 0, sizeof(Match), &result);
    MPI_Type_free(&fields);
    MPI_Type_commit(&result);
    return result;
}

static int read_queries(const SearchOptions *options, Query queries[MAX_BATCH], json_t **input, int *images)
{
    if (!options->batch) {
        queries[0] = (Query){options->label, options->image, options->top_k};
        *images = options->image != NULL;
        return 1;
    }
    *input = json_load_file(options->batch, JSON_REJECT_DUPLICATES, NULL);
    const size_t count = json_array_size(*input);
    if (count == 0 || count > MAX_BATCH) {
        fputs("Use a JSON array with 1 to 256 query objects.\n", stderr);
        return 0;
    }
    for (size_t i = 0; i < count; ++i) {
        json_t *entry = json_array_get(*input, i);
        json_t *label = json_object_get(entry, "label");
        json_t *image = json_object_get(entry, "image");
        json_t *top = json_object_get(entry, "top_k");
        const char *label_text = json_string_value(label);
        const char *image_text = json_string_value(image);
        const json_int_t k = top ? json_integer_value(top) : options->top_k;
        if ((label != NULL) == (image != NULL) || (label && (!label_text || !search_label_mask(label_text))) ||
            (image && (!image_text || !*image_text)) || k < 1 || k > 1000) {
            fprintf(stderr, "Invalid batch query %zu. Supply a category filter or JPEG path and optional top_k.\n", i + 1);
            return 0;
        }
        queries[i] = (Query){label_text, image_text, (int)k};
        *images |= image_text != NULL;
    }
    return (int)count;
}

static unsigned int *load_labels(const ImageMetadata *metadata, Shard range)
{
    unsigned int *labels = malloc((range.count ? range.count : 1) * sizeof(*labels));
    if (labels) {
        for (size_t i = 0; i < range.count; ++i) {
            labels[i] = metadata[range.start + i].mask;
        }
    }
    return labels;
}

static void scatter_rows(const void *source, void *destination, int count, MPI_Datatype type,
                         const int *sizes, const int *starts, int equal)
{
    if (equal) {
        MPI_Scatter(source, count, type, destination, count, type, 0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(source, sizes, starts, type, destination, count, type, 0, MPI_COMM_WORLD);
    }
}

static int scatter_index(Engine *engine, const char *index, int images, double *mpi)
{
    const size_t count = engine->shard.count;
    const Shard all = {0, engine->info.count};
    unsigned int *source_labels = NULL;
    int *sizes = NULL, *starts = NULL;
    engine->labels = malloc((count ? count : 1) * sizeof(*engine->labels));
    if (images) {
        engine->vectors = malloc((count ? count * FEATURE_DIM : 1) * sizeof(*engine->vectors));
    }
    if (engine->rank == 0) {
        source_labels = load_labels(engine->metadata, all);
        sizes = malloc((size_t)engine->ranks * sizeof(*sizes));
        starts = malloc((size_t)engine->ranks * sizeof(*starts));
        if (images) {
            engine->mapped = index_map_embeddings(index, &engine->info, 1);
        } else {
            float *checked = index_load_embeddings(index, &engine->info, all, 0);
            if (!checked) {
                free(source_labels);
                source_labels = NULL;
            }
            free(checked);
        }
    }
    const int ready = all_ok(engine->labels && (!images || engine->vectors) &&
                            (engine->rank != 0 || (source_labels && sizes && starts && (!images || engine->mapped))));
    if (ready) {
        const int equal = all.count % (size_t)engine->ranks == 0;
        for (int i = 0; engine->rank == 0 && i < engine->ranks; ++i) {
            const Shard shard = search_shard(all.count, engine->ranks, i);
            starts[i] = (int)shard.start;
            sizes[i] = (int)shard.count;
        }
        double start = MPI_Wtime();
        scatter_rows(source_labels, engine->labels, (int)count, MPI_UNSIGNED, sizes, starts, equal);
        *mpi += MPI_Wtime() - start;
        if (images) {
            for (int i = 0; engine->rank == 0 && i < engine->ranks; ++i) {
                starts[i] *= FEATURE_DIM;
                sizes[i] *= FEATURE_DIM;
            }
            start = MPI_Wtime();
            scatter_rows(engine->mapped, engine->vectors, (int)count * FEATURE_DIM, MPI_FLOAT, sizes, starts, equal);
            *mpi += MPI_Wtime() - start;
        }
    }
    free(source_labels);
    free(sizes);
    free(starts);
    index_unmap_embeddings(engine->mapped, &engine->info);
    engine->mapped = NULL;
    return ready;
}

static int load_index(Engine *engine, const SearchOptions *options, int images)
{
    const double begin = MPI_Wtime();
    int ready = engine->rank != 0 || index_read_info(options->index, &engine->info) == 0;
    double start = MPI_Wtime();
    MPI_Bcast(&ready, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ready) {
        return 0;
    }
    uint64_t count = engine->rank == 0 ? engine->info.count : 0;
    MPI_Bcast(&count, 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Bcast(engine->info.split, sizeof(engine->info.split), MPI_CHAR, 0, MPI_COMM_WORLD);
    double mpi = MPI_Wtime() - start;
    engine->info.count = (size_t)count;
    engine->shard = search_shard((size_t)count, engine->ranks, engine->rank);
    const Shard all = {0, (size_t)count};
    const Distribution distribution = options->distribution;
    if (engine->rank == 0 || distribution != SCATTER) {
        const Shard load = engine->rank == 0 || distribution == DYNAMIC ? all : engine->shard;
        engine->metadata = index_load_metadata(options->index, &engine->info, load);
    }
    if (!all_ok(engine->metadata || (engine->rank != 0 && distribution == SCATTER))) {
        return 0;
    }
    if (distribution == SCATTER) {
        ready = scatter_index(engine, options->index, images, &mpi);
    } else {
        const Shard local = distribution == DYNAMIC ? all :
                            (Shard){engine->rank == 0 ? engine->shard.start : 0, engine->shard.count};
        engine->labels = load_labels(engine->metadata, local);
        if (distribution == DYNAMIC && images) {
            engine->mapped = index_map_embeddings(options->index, &engine->info, engine->rank == 0);
        } else {
            engine->vectors = index_load_embeddings(options->index, &engine->info, engine->shard, images);
        }
        ready = all_ok(engine->labels && (engine->vectors || engine->mapped));
    }
    engine->index_mpi_seconds = max_time(mpi);
    engine->index_seconds = max_time(MPI_Wtime() - begin);
    return ready;
}

static int prepare_query(const SearchOptions *options, const Query *query, const IndexInfo *info,
                         FeatureEncoder **encoder, unsigned int *mask, float output[FEATURE_DIM])
{
    if (!query->image) {
        *mask = search_label_mask(query->label);
        if (!*mask) {
            fputs("Unknown category. Supply BDD100K category names separated by commas.\n", stderr);
            return -1;
        }
        return 0;
    }
    if (!*encoder) {
        *encoder = feature_open(options->model);
        if (!*encoder) {
            return -1;
        }
        char hex[17];
        snprintf(hex, sizeof(hex), "%016" PRIx64, feature_fingerprint(*encoder));
        if (strcmp(hex, info->model_fingerprint)) {
            fputs("The query model differs from the model used to build the index.\n", stderr);
            return -1;
        }
    }
    return feature_encode(*encoder, query->image, output);
}

static int dispatch_task(size_t *next, size_t count, size_t chunk, int worker)
{
    const int start = *next < count ? (int)*next : -1;
    if (start >= 0) {
        *next += chunk;
    }
    MPI_Send(&start, 1, MPI_INT, worker, TASK_TAG, MPI_COMM_WORLD);
    return start >= 0;
}

static int scan_tasks(const Engine *engine, const SearchOptions *options, unsigned int mask, const float *query,
                      int k, Match *matches, LocalSearch *local, double *mpi)
{
    if (options->distribution != DYNAMIC || engine->ranks == 1) {
        const float *vectors = engine->mapped ? engine->mapped : engine->vectors;
        return search_local(engine->shard, engine->labels, vectors, mask, query, (size_t)k,
                            options->threads, matches, local) == 0;
    }

    const size_t chunk = (size_t)options->chunk_size;
    if (engine->rank == 0) {
        const double start = MPI_Wtime();
        size_t next = 0;
        int active = 0;
        for (int rank = 1; rank < engine->ranks; ++rank) {
            active += dispatch_task(&next, engine->info.count, chunk, rank);
        }
        while (active) {
            MPI_Status status;
            MPI_Recv(NULL, 0, MPI_BYTE, MPI_ANY_SOURCE, READY_TAG, MPI_COMM_WORLD, &status);
            active -= !dispatch_task(&next, engine->info.count, chunk, status.MPI_SOURCE);
        }
        *mpi += MPI_Wtime() - start;
        return 1;
    }

    int ok = 1;
    for (;;) {
        int position;
        double start = MPI_Wtime();
        MPI_Recv(&position, 1, MPI_INT, 0, TASK_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        *mpi += MPI_Wtime() - start;
        if (position < 0) {
            break;
        }
        const size_t first = (size_t)position;
        const size_t remaining = engine->info.count - first;
        const Shard task = {first, remaining < chunk ? remaining : chunk};
        const float *vectors = query ? engine->mapped + first * FEATURE_DIM : NULL;
        if (ok) {
            ok = search_local(task, engine->labels + first, vectors, mask, query, (size_t)k,
                              options->threads, matches, local) == 0;
        }
        start = MPI_Wtime();
        MPI_Send(NULL, 0, MPI_BYTE, 0, READY_TAG, MPI_COMM_WORLD);
        *mpi += MPI_Wtime() - start;
    }
    return ok;
}

static json_t *result_row(Match match, const ImageMetadata *metadata, int image)
{
    const ImageMetadata *row = metadata + match.id;
    json_t *labels = json_array();
    if (!labels) {
        return NULL;
    }
    for (int i = 0; i < BDD_CATEGORY_COUNT; ++i) {
        if ((row->mask & (1u << i)) && json_array_append_new(labels, json_string(bdd_categories[i])) < 0) {
            json_decref(labels);
            return NULL;
        }
    }
    return json_pack("{s:i,s:s,s:o,s:o}", "id", match.id, "path", row->path, "labels", labels,
                     "score", image ? json_real(match.score) : json_null());
}

static json_t *rank_row(int rank, const LocalSearch *stats, int image)
{
    json_t *threads = json_array();
    if (!threads) {
        return NULL;
    }
    for (int i = 0; i < stats->threads; ++i) {
        const ThreadSearch *worker = &stats->worker[i];
        if (json_array_append_new(threads, json_pack("{s:i,s:I,s:o,s:f,s:f}",
            "thread", i, "images_scanned", (json_int_t)worker->scanned,
            "total_matches", image ? json_null() : json_integer((json_int_t)worker->matched),
            "scan_seconds", worker->seconds, "cpu_seconds", worker->cpu_seconds)) < 0) {
            json_decref(threads);
            return NULL;
        }
    }
    return json_pack("{s:i,s:i,s:I,s:o,s:f,s:o}", "rank", rank, "threads", stats->threads,
                     "images_scanned", (json_int_t)stats->scanned,
                     "total_matches", image ? json_null() : json_integer((json_int_t)stats->matched),
                     "scan_seconds", stats->scan_seconds, "thread_stats", threads);
}

static json_t *response(const Engine *engine, const SearchOptions *options, int k, int image,
                        const QueryTimes *times, const LocalSearch *stats, const Match *matches, int returned)
{
    json_t *results = json_array();
    json_t *ranks = json_array();
    json_t *out = NULL;
    int ok = results && ranks;
    int workers = 0;
    int uniform = 1;
    size_t matched = 0, scanned = 0;
    for (int i = 0; ok && i < engine->ranks; ++i) {
        workers += stats[i].threads;
        uniform &= stats[i].threads == stats[0].threads;
        matched += stats[i].matched;
        scanned += stats[i].scanned;
        ok = json_array_append_new(ranks, rank_row(i, &stats[i], image)) == 0;
    }
    for (int i = 0; ok && i < returned; ++i) {
        ok = json_array_append_new(results, result_row(matches[i], engine->metadata, image)) == 0;
    }
    if (ok && scanned == engine->info.count) {
        const char *mode = engine->ranks > 1 ? (options->threads > 1 ? "hybrid" : "mpi") :
                                                          (options->threads > 1 ? "openmp" : "sequential");
        const char *distribution[] = {"direct", "scatter", "dynamic"};
        const double capacity = times->search_seconds * workers;
        const double utilization = capacity > 0 ? fmin(100.0, 100.0 * times->cpu_seconds / capacity) : 0;
        out = json_pack("{s:s,s:s,s:s,s:s,s:i,s:i,s:o,s:I,s:I,s:o,s:i,s:i,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:f,s:O,s:O}",
            "mode", mode, "query_type", image ? "image" : "category", "schedule", options->schedule_name,
            "distribution", distribution[options->distribution], "ranks", engine->ranks,
            "total_threads", workers, "threads_per_rank", uniform ? json_integer(stats[0].threads) : json_null(),
            "indexed_images", (json_int_t)engine->info.count, "images_scanned", (json_int_t)scanned,
            "total_matches", image ? json_null() : json_integer((json_int_t)matched), "top_k", k, "returned_count", returned,
            "index_load_seconds", engine->index_seconds, "query_prepare_seconds", times->prepare_seconds,
            "scan_seconds", times->scan_seconds, "search_seconds", times->search_seconds, "engine_seconds", times->engine_seconds,
            "mpi_seconds", times->mpi_seconds, "index_mpi_seconds", engine->index_mpi_seconds, "cpu_seconds", times->cpu_seconds,
            "cpu_utilization", utilization, "results", results, "rank_stats", ranks);
    }
    json_decref(results);
    json_decref(ranks);
    return out;
}

static int run_query(const Engine *engine, const SearchOptions *options, const Query *query,
                     FeatureEncoder **encoder, json_t **output)
{
    QueryTimes time = {0};
    double begin = MPI_Wtime();
    int controls[3] = {1, 0, 0};
    unsigned int mask = 0;
    float features[FEATURE_DIM];
    if (engine->rank == 0) {
        controls[0] = prepare_query(options, query, &engine->info, encoder, &mask, features) == 0;
        controls[1] = query->image != NULL;
        controls[2] = query->top_k;
        time.prepare_seconds = MPI_Wtime() - begin;
    }
    const double start = MPI_Wtime();
    MPI_Bcast(controls, 3, MPI_INT, 0, MPI_COMM_WORLD);
    if (!controls[0]) {
        return 0;
    }
    /* Workers can enter the control broadcast before the root has prepared the query. */
    double mpi = engine->rank == 0 ? MPI_Wtime() - start : 0;
    const int image = controls[1], k = controls[2];
    const double payload_start = MPI_Wtime();
    if (image) {
        MPI_Bcast(features, FEATURE_DIM, MPI_FLOAT, 0, MPI_COMM_WORLD);
    } else {
        MPI_Bcast(&mask, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
    }
    mpi += MPI_Wtime() - payload_start;

    LocalSearch local = {0};
    Match *local_matches = malloc((size_t)k * sizeof(*local_matches));
    LocalSearch *ranks = NULL;
    int *counts = NULL, *starts = NULL;
    Match *candidates = NULL;
    int ready = all_ok(local_matches != NULL);
    if (!ready) {
        goto cleanup;
    }
    ready = all_ok(scan_tasks(engine, options, mask, image ? features : NULL, k, local_matches, &local, &mpi));
    if (!ready) {
        goto cleanup;
    }
    if (engine->rank == 0) {
        ranks = malloc((size_t)engine->ranks * sizeof(*ranks));
        counts = malloc((size_t)engine->ranks * sizeof(*counts));
        starts = malloc((size_t)engine->ranks * sizeof(*starts));
    }
    ready = all_ok(engine->rank != 0 || (ranks && counts && starts));
    if (!ready) {
        goto cleanup;
    }

    const int local_count = (int)local.returned;
    double comm_start = MPI_Wtime();
    MPI_Gather(&local_count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    /* Ranks run the same executable and ABI. Match payloads use an explicit MPI datatype. */
    MPI_Gather(&local, sizeof(local), MPI_BYTE, ranks, sizeof(local), MPI_BYTE, 0, MPI_COMM_WORLD);
    mpi += MPI_Wtime() - comm_start;
    int total = 0;
    if (engine->rank == 0) {
        for (int i = 0; i < engine->ranks; ++i) {
            starts[i] = total;
            total += counts[i];
            for (int t = 0; t < ranks[i].threads; ++t) {
                time.cpu_seconds += ranks[i].worker[t].cpu_seconds;
            }
        }
        candidates = malloc((size_t)(total ? total : 1) * sizeof(*candidates));
    }
    ready = all_ok(engine->rank != 0 || candidates != NULL);
    if (!ready) {
        goto cleanup;
    }
    MPI_Datatype type = match_type();
    comm_start = MPI_Wtime();
    MPI_Gatherv(local_matches, local_count, type, candidates, counts, starts, type, 0, MPI_COMM_WORLD);
    mpi += MPI_Wtime() - comm_start;
    MPI_Type_free(&type);
    if (engine->rank == 0) {
        qsort(candidates, (size_t)total, sizeof(*candidates), search_compare);
        /* The root's clock spans dispatch through global ranking, including workers' scan time. */
        time.search_seconds = MPI_Wtime() - start;
    }
    time.mpi_seconds = max_time(mpi);
    time.scan_seconds = max_time(local.scan_seconds);
    time.engine_seconds = max_time(MPI_Wtime() - begin) + engine->index_seconds;
    if (engine->rank == 0) {
        *output = response(engine, options, k, image, &time, ranks, candidates, total < k ? total : k);
        ready = *output != NULL;
    }
    MPI_Bcast(&ready, 1, MPI_INT, 0, MPI_COMM_WORLD);

cleanup:
    free(candidates);
    free(starts);
    free(counts);
    free(ranks);
    free(local_matches);
    return ready;
}

int parallel_search(const SearchOptions *options, int rank, int ranks)
{
    Engine engine = {.rank = rank, .ranks = ranks};
    Query queries[MAX_BATCH];
    int count = 0, images = 0;
    json_t *input = NULL;
    json_t *batch = NULL;
    json_t *result = NULL;
    FeatureEncoder *encoder = NULL;
    omp_set_dynamic(0);
    omp_set_schedule(options->schedule, options->schedule == omp_sched_static ? 0 : 8);
    if (rank == 0) {
        count = read_queries(options, queries, &input, &images);
    }
    MPI_Bcast(&count, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&images, 1, MPI_INT, 0, MPI_COMM_WORLD);
    int ready = count > 0 && load_index(&engine, options, images);
    if (ready && options->batch) {
        batch = rank == 0 ? json_array() : NULL;
        ready = all_ok(rank != 0 || batch != NULL);
    }
    const double batch_start = MPI_Wtime();
    for (int i = 0; ready && i < count; ++i) {
        ready = run_query(&engine, options, rank == 0 ? &queries[i] : NULL, &encoder, &result);
        if (ready && options->batch) {
            if (rank == 0) {
                ready = json_array_append_new(batch, result) == 0;
                result = NULL;
            }
            MPI_Bcast(&ready, 1, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }
    if (ready && options->batch) {
        const double seconds = max_time(MPI_Wtime() - batch_start);
        if (rank == 0) {
            result = json_pack("{s:i,s:I,s:f,s:f,s:O}", "query_count", count,
                               "indexed_images", (json_int_t)engine.info.count, "index_load_seconds",
                               engine.index_seconds, "batch_seconds", seconds, "queries", batch);
        }
    }
    if (rank == 0) {
        ready = ready && result && json_dumpf(result, stdout, JSON_COMPACT) == 0 && puts("") != EOF && fflush(stdout) == 0;
        if (!ready) {
            fputs("Search could not complete.\n", stderr);
        }
    }
    MPI_Bcast(&ready, 1, MPI_INT, 0, MPI_COMM_WORLD);
    feature_close(encoder);
    json_decref(result);
    json_decref(batch);
    json_decref(input);
    index_unmap_embeddings(engine.mapped, &engine.info);
    free(engine.vectors);
    free(engine.labels);
    free(engine.metadata);
    return ready ? 0 : -1;
}
