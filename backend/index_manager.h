#ifndef VISIONX_INDEX_MANAGER_H
#define VISIONX_INDEX_MANAGER_H

#include "dataset_manager.h"
#include "feature_extractor.h"

enum { INDEX_MAX_ROWS = 100000 };

typedef struct {
    size_t start;
    size_t count;
} Shard;

typedef struct {
    unsigned int mask;
    char path[BDD_PATH_CAPACITY];
} ImageMetadata;

typedef struct {
    size_t count;
    char split[6];
    char model_fingerprint[17];
} IndexInfo;

int index_build(const char *dataset, const char *split, size_t limit, const char *model, const char *index,
                const char *base_index, int workers);
int index_read_info(const char *index, IndexInfo *info);
ImageMetadata *index_load_metadata(const char *index, const IndexInfo *info, Shard shard);
float *index_load_embeddings(const char *index, const IndexInfo *info, Shard shard, int load);
const float *index_map_embeddings(const char *index, const IndexInfo *info, int validate);
void index_unmap_embeddings(const float *vectors, const IndexInfo *info);
char *index_path(const char *directory, const char *filename);

#endif
