#ifndef VISIONX_INDEX_PIPELINE_H
#define VISIONX_INDEX_PIPELINE_H

#include "index_manager.h"
#include <stdio.h>

enum { MAX_INDEX_WORKERS = 16 };

int index_encode_rows(const char *dataset, const char *model, FeatureEncoder *encoder, const json_t *rows,
                      size_t offset, int workers, FILE *metadata, FILE *embeddings);

#endif
