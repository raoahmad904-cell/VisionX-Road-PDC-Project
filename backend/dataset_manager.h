#ifndef VISIONX_DATASET_MANAGER_H
#define VISIONX_DATASET_MANAGER_H

#include <jansson.h>
#include <stddef.h>

enum { BDD_CATEGORY_COUNT = 10, BDD_PATH_CAPACITY = 274 };
extern const char *const bdd_categories[BDD_CATEGORY_COUNT];
int bdd_image_path_valid(const char *path, const char *split);

/* Return a new JSON report or NULL on error. The caller owns the report. */
json_t *bdd_load(const char *root, const char *split, size_t limit, int validation_workers);

#endif
