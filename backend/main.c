#include "index_pipeline.h"
#include "parallel_search.h"
#include "search_engine.h"

#include <errno.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_K = 1000, MAX_RANKS = 1024 };

typedef struct {
    const char *dataset;
    const char *split;
    const char *base_index;
    int build;
    int limit;
    int index_workers;
    SearchOptions search;
} Options;

static void usage(FILE *stream)
{
    fputs("visionx --build-index --dataset ROOT --index DIR [--model FILE] [--split train|val|test|all]\n"
          "        [--limit N] [--index-workers N] [--append-from INDEX]\n"
          "visionx --query LABEL[,LABEL] | --image JPEG | --batch JSON [--index DIR] [--model FILE]\n"
          "        [--threads N] [--top-k K] [--schedule static|dynamic|guided]\n"
          "        [--distribution direct|scatter|dynamic] [--chunk-size N]\n", stream);
}

static int integer(const char *text, int maximum, int *out)
{
    char *end;
    errno = 0;
    const long value = strtol(text, &end, 10);
    if (*end || errno || *text < '0' || *text > '9' || value < 1 || value > maximum) {
        return -1;
    }
    *out = (int)value;
    return 0;
}

static int parse(int argc, char **argv, Options *options)
{
    *options = (Options){
        .split = "train", .limit = 5000, .index_workers = 1,
        .search = {.model = "models/mobilenetv2.onnx", .index = "index", .schedule_name = "static",
                   .schedule = omp_sched_static, .threads = 1, .top_k = 20, .chunk_size = 256}
    };
    SearchOptions *search = &options->search;
    for (int i = 1; i < argc; ++i) {
        const char *argument = argv[i];
        if (!strcmp(argument, "--build-index")) {
            options->build = 1;
            continue;
        }
        if (++i >= argc || !*argv[i]) {
            return -1;
        }
        const char *value = argv[i];
        if (!strcmp(argument, "--dataset")) {
            options->dataset = value;
        } else if (!strcmp(argument, "--model")) {
            search->model = value;
        } else if (!strcmp(argument, "--index")) {
            search->index = value;
        } else if (!strcmp(argument, "--split") &&
                   (!strcmp(value, "train") || !strcmp(value, "val") || !strcmp(value, "test") || !strcmp(value, "all"))) {
            options->split = value;
        } else if (!strcmp(argument, "--query")) {
            search->label = value;
        } else if (!strcmp(argument, "--image")) {
            search->image = value;
        } else if (!strcmp(argument, "--batch")) {
            search->batch = value;
        } else if (!strcmp(argument, "--append-from")) {
            options->base_index = value;
        } else if (!strcmp(argument, "--threads") && !integer(value, SEARCH_MAX_THREADS, &search->threads)) {
            continue;
        } else if (!strcmp(argument, "--top-k") && !integer(value, MAX_K, &search->top_k)) {
            continue;
        } else if (!strcmp(argument, "--limit") && !integer(value, INDEX_MAX_ROWS, &options->limit)) {
            continue;
        } else if (!strcmp(argument, "--index-workers") && !integer(value, MAX_INDEX_WORKERS, &options->index_workers)) {
            continue;
        } else if (!strcmp(argument, "--chunk-size") && !integer(value, INDEX_MAX_ROWS, &search->chunk_size)) {
            continue;
        } else if (!strcmp(argument, "--schedule")) {
            if (!strcmp(value, "dynamic")) {
                search->schedule = omp_sched_dynamic;
            } else if (!strcmp(value, "guided")) {
                search->schedule = omp_sched_guided;
            } else if (!strcmp(value, "static")) {
                search->schedule = omp_sched_static;
            } else {
                return -1;
            }
            search->schedule_name = value;
        } else if (!strcmp(argument, "--distribution")) {
            if (!strcmp(value, "direct")) {
                search->distribution = DIRECT;
            } else if (!strcmp(value, "scatter")) {
                search->distribution = SCATTER;
            } else if (!strcmp(value, "dynamic")) {
                search->distribution = DYNAMIC;
            } else {
                return -1;
            }
        } else {
            return -1;
        }
    }
    const int queries = (search->label != NULL) + (search->image != NULL) + (search->batch != NULL);
    if (options->build) {
        return options->dataset && queries == 0 ? 0 : -1;
    }
    return !options->dataset && !options->base_index && queries == 1 ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        usage(stdout);
        return EXIT_SUCCESS;
    }
    Options options;
    if (parse(argc, argv, &options) < 0) {
        usage(stderr);
        return 2;
    }
    if (options.build) {
        return index_build(options.dataset, options.split, (size_t)options.limit, options.search.model,
                           options.search.index, options.base_index, options.index_workers) == 0 ?
                           EXIT_SUCCESS : EXIT_FAILURE;
    }
    int provided;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        fputs("MPI initialization failed.\n", stderr);
        return EXIT_FAILURE;
    }
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int acceptable = provided >= MPI_THREAD_FUNNELED && ranks <= MAX_RANKS;
    int ready;
    MPI_Allreduce(&acceptable, &ready, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    int status = -1;
    if (ready) {
        status = parallel_search(&options.search, rank, ranks);
    } else if (!rank) {
        fputs("Unsupported MPI thread level or rank count.\n", stderr);
    }
    MPI_Finalize();
    return status == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
