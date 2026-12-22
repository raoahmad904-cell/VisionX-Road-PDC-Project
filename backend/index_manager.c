#define _POSIX_C_SOURCE 200809L

#include "index_manager.h"
#include "index_pipeline.h"

#include <errno.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define METADATA_HEADER "id,relative_path,label_mask\n"

char *index_path(const char *directory, const char *filename)
{
    const size_t length = strlen(directory) + strlen(filename) + 2;
    char *path = malloc(length);
    if (path) {
        snprintf(path, length, "%s/%s", directory, filename);
    }
    return path;
}

static int supported_float(void)
{
    const uint16_t endian = 1;
    return *(const unsigned char *)&endian == 1 && sizeof(float) == 4 &&
           FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128;
}

static FILE *open_index_file(const char *directory, const char *filename, const char *mode)
{
    char *path = index_path(directory, filename);
    FILE *file = path ? fopen(path, mode) : NULL;
    if (!file) {
        fprintf(stderr, "Cannot open %s in %s: %s\n", filename, directory, strerror(errno));
    }
    free(path);
    return file;
}

static int write_rows(const char *dataset, const char *directory, const json_t *rows, const char *model,
                      FeatureEncoder *encoder, int workers, const float *base_vectors, size_t base_count)
{
    FILE *metadata = open_index_file(directory, "metadata.csv", "wb");
    FILE *embeddings = open_index_file(directory, "embeddings.bin", "wb");
    int ok = metadata && embeddings && fputs(METADATA_HEADER, metadata) >= 0;
    for (size_t i = 0; ok && i < base_count; ++i) {
        json_t *row = json_array_get(rows, i);
        const char *relative = json_string_value(json_object_get(row, "relative_path"));
        const int mask = (int)json_integer_value(json_object_get(row, "label_mask"));
        ok = fwrite(base_vectors + i * FEATURE_DIM, sizeof(float), FEATURE_DIM, embeddings) == FEATURE_DIM &&
             fprintf(metadata, "%zu,%s,%d\n", i, relative, mask) > 0;
    }
    if (ok) {
        ok = index_encode_rows(dataset, model, encoder, rows, base_count, workers, metadata, embeddings) == 0;
    }
    if (metadata && fclose(metadata) != 0) {
        ok = 0;
    }
    if (embeddings && fclose(embeddings) != 0) {
        ok = 0;
    }
    return ok ? 0 : -1;
}

static int save_manifest(const char *directory, json_t *selection, size_t count, uint64_t fingerprint,
                         size_t reused, int workers)
{
    char hex[17];
    snprintf(hex, sizeof(hex), "%016" PRIx64, fingerprint);
    json_t *manifest = json_pack("{s:i,s:I,s:i,s:s,s:s,s:s,s:s,s:I,s:i,s:O}",
        "index_version", 1, "n", (json_int_t)count, "d", FEATURE_DIM,
        "dtype", "float32", "endianness", "little", "preprocessing", FEATURE_PREPROCESS,
        "model_fingerprint", hex, "reused_embeddings", (json_int_t)reused,
        "index_workers", workers, "dataset_selection", selection);
    FILE *file = open_index_file(directory, "manifest.json", "wb");
    int ok = file && manifest && json_dumpf(manifest, file, JSON_INDENT(2)) == 0 && fputc('\n', file) != EOF;
    if (file && fclose(file) != 0) {
        ok = 0;
    }
    json_decref(manifest);
    return ok ? 0 : -1;
}

static int same_row(const json_t *previous, const json_t *current, const ImageMetadata *metadata,
                    const struct timespec *indexed)
{
    const char *path = json_string_value(json_object_get(current, "relative_path"));
    if (!path || strcmp(metadata->path, path) ||
        metadata->mask != (unsigned int)json_integer_value(json_object_get(current, "label_mask"))) {
        return 0;
    }
    if (!json_object_get(previous, "source_mtime")) {
        const json_int_t seconds = json_integer_value(json_object_get(current, "source_mtime"));
        const json_int_t nanos = json_integer_value(json_object_get(current, "source_mtime_ns"));
        return seconds < indexed->tv_sec ||
               (seconds == indexed->tv_sec && nanos <= indexed->tv_nsec);
    }
    const char *identity[] = {"source_bytes", "source_mtime", "source_mtime_ns"};
    for (size_t i = 0; i < sizeof(identity) / sizeof(identity[0]); ++i) {
        const json_t *old = json_object_get(previous, identity[i]);
        if (old && !json_equal(old, json_object_get(current, identity[i]))) {
            return 0;
        }
    }
    return 1;
}

static int order_incremental(json_t *selection, const json_t *old_rows, const ImageMetadata *metadata,
                             size_t prefix, size_t limit, const struct timespec *indexed)
{
    const json_t *current = json_object_get(selection, "selected");
    json_t *by_path = json_object();
    json_t *ordered = json_array();
    json_t *counts = json_object();
    size_t i, labels[BDD_CATEGORY_COUNT] = {0};
    json_t *row;
    int ok = by_path && ordered && counts;
    json_array_foreach(current, i, row) {
        const char *path = json_string_value(json_object_get(row, "relative_path"));
        if (!ok || !path || json_object_get(by_path, path) || json_object_set(by_path, path, row) < 0) {
            ok = 0;
            break;
        }
    }
    for (i = 0; ok && i < prefix; ++i) {
        const char *path = metadata[i].path;
        row = json_object_get(by_path, path);
        ok = row && same_row(json_array_get(old_rows, i), row, &metadata[i], indexed) &&
             json_array_append(ordered, row) == 0 && json_object_del(by_path, path) == 0;
    }
    json_array_foreach(current, i, row) {
        if (!ok || json_array_size(ordered) == limit) {
            break;
        }
        const char *path = json_string_value(json_object_get(row, "relative_path"));
        if (json_object_get(by_path, path) && json_array_append(ordered, row) < 0) {
            ok = 0;
        }
    }
    ok = ok && json_array_size(ordered) == limit;
    json_array_foreach(ordered, i, row) {
        if (!ok || json_object_set_new(row, "id", json_integer((json_int_t)i)) < 0) {
            ok = 0;
            break;
        }
        const unsigned int mask = (unsigned int)json_integer_value(json_object_get(row, "label_mask"));
        for (int bit = 0; bit < BDD_CATEGORY_COUNT; ++bit) {
            labels[bit] += (mask >> bit) & 1u;
        }
    }
    for (int bit = 0; ok && bit < BDD_CATEGORY_COUNT; ++bit) {
        ok = json_object_set_new(counts, bdd_categories[bit], json_integer((json_int_t)labels[bit])) == 0;
    }
    ok = ok && json_object_set(selection, "selected", ordered) == 0 &&
         json_object_set(selection, "label_counts", counts) == 0 &&
         json_object_set_new(selection, "selection", json_string("stable_ids_then_new_paths")) == 0 &&
         json_object_set_new(selection, "selected_count", json_integer((json_int_t)limit)) == 0 &&
         json_object_set_new(selection, "requested_count", json_integer((json_int_t)limit)) == 0 &&
         json_object_set_new(selection, "complete", json_true()) == 0;
    json_decref(by_path);
    json_decref(ordered);
    json_decref(counts);
    return ok;
}

static const float *open_base(const char *path, json_t *selection, size_t limit, uint64_t fingerprint,
                              IndexInfo *info)
{
    if (index_read_info(path, info) < 0) {
        return NULL;
    }
    char hex[17];
    snprintf(hex, sizeof(hex), "%016" PRIx64, fingerprint);
    const char *release = json_string_value(json_object_get(selection, "annotation_release"));
    const char *split = json_string_value(json_object_get(selection, "split"));
    if (strcmp(info->split, split) || strcmp(info->model_fingerprint, hex) ||
        info->count >= limit) {
        fputs("Choose a larger selection with the base index's model and split.\n", stderr);
        return NULL;
    }
    FILE *file = open_index_file(path, "manifest.json", "rb");
    if (!file) {
        return NULL;
    }
    struct stat timestamp;
    const int have_timestamp = fstat(fileno(file), &timestamp) == 0;
    json_t *manifest = json_loadf(file, JSON_REJECT_DUPLICATES, NULL);
    fclose(file);
    json_t *previous = json_object_get(manifest, "dataset_selection");
    json_t *rows = json_object_get(previous, "selected");
    const char *previous_release = json_string_value(json_object_get(previous, "annotation_release"));
    ImageMetadata *metadata = index_load_metadata(path, info, (Shard){0, info->count});
    const int compatible = have_timestamp && metadata && previous_release && !strcmp(release, previous_release) &&
                           json_array_size(rows) == info->count &&
                           order_incremental(selection, rows, metadata, info->count, limit, &timestamp.st_mtim);
    free(metadata);
    json_decref(manifest);
    if (!compatible) {
        fputs("The prior images and annotations must be available and unchanged in the expanded selection.\n", stderr);
        return NULL;
    }
    return index_map_embeddings(path, info, 1);
}

int index_build(const char *dataset, const char *split, size_t limit, const char *model, const char *index,
                const char *base_index, int workers)
{
    struct stat info;
    if (!supported_float() || !*index || index[strlen(index) - 1] == '/' ||
        lstat(index, &info) == 0 || errno != ENOENT) {
        fputs("Use a new output directory path on a little-endian float32 host.\n", stderr);
        return -1;
    }
    json_t *selection = bdd_load(dataset, split, base_index ? INDEX_MAX_ROWS : limit, workers);
    if (!selection || json_array_size(json_object_get(selection, "selected")) < limit) {
        fprintf(stderr, "Dataset selection incomplete (%zu of %zu). Run visionx-dataset for the exclusion report.\n",
                json_array_size(json_object_get(selection, "selected")), limit);
        const json_t *excluded = json_object_get(selection, "excluded");
        for (size_t i = 0; i < json_array_size(excluded) && i < 10; ++i) {
            const json_t *entry = json_array_get(excluded, i);
            const char *filename = json_string_value(json_object_get(entry, "filename"));
            const char *reason = json_string_value(json_object_get(entry, "reason"));
            fprintf(stderr, "Excluded %s: %s\n", filename ? filename : "(unnamed)", reason ? reason : "unknown");
        }
        json_decref(selection);
        return -1;
    }
    FeatureEncoder *encoder = feature_open(model);
    IndexInfo base_info = {0};
    const float *base_vectors = encoder && base_index ?
        open_base(base_index, selection, limit, feature_fingerprint(encoder), &base_info) : NULL;
    static const char suffix[] = ".tmp.XXXXXX";
    const size_t length = strlen(index) + sizeof(suffix);
    char *temporary = malloc(length);
    int result = -1;
    if (encoder && temporary && (!base_index || base_vectors)) {
        snprintf(temporary, length, "%s%s", index, suffix);
        if (!mkdtemp(temporary)) {
            perror("Cannot create temporary index directory");
        } else if (write_rows(dataset, temporary, json_object_get(selection, "selected"), model, encoder,
                              workers, base_vectors, base_info.count) == 0 &&
                   save_manifest(temporary, selection, limit, feature_fingerprint(encoder),
                                 base_info.count, workers) == 0 &&
                   rename(temporary, index) == 0) {
            result = 0;
            fprintf(stderr, "Indexed %zu images in %s.\n", limit, index);
        } else {
            fprintf(stderr, "Could not publish index %s.\n", index);
            const char *files[] = {"metadata.csv", "embeddings.bin", "manifest.json"};
            for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); ++i) {
                char *path = index_path(temporary, files[i]);
                if (path) {
                    unlink(path);
                    free(path);
                }
            }
            rmdir(temporary);
        }
    }
    index_unmap_embeddings(base_vectors, &base_info);
    free(temporary);
    feature_close(encoder);
    json_decref(selection);
    return result;
}

int index_read_info(const char *index, IndexInfo *info)
{
    FILE *file = open_index_file(index, "manifest.json", "rb");
    if (!file) {
        return -1;
    }
    json_t *manifest = json_loadf(file, JSON_REJECT_DUPLICATES, NULL);
    fclose(file);
    const char *dtype;
    const char *endianness;
    const char *preprocess;
    const char *fingerprint;
    const char *split;
    int version;
    int dimension;
    json_int_t count;
    json_int_t selected;
    int complete;
    const int valid = supported_float() &&
        json_unpack(manifest, "{s:i,s:I,s:i,s:s,s:s,s:s,s:s,s:{s:s,s:I,s:b}}",
            "index_version", &version, "n", &count, "d", &dimension, "dtype", &dtype,
            "endianness", &endianness, "preprocessing", &preprocess, "model_fingerprint", &fingerprint,
            "dataset_selection", "split", &split, "selected_count", &selected, "complete", &complete) == 0 &&
        version == 1 && dimension == FEATURE_DIM && count > 0 && count <= INDEX_MAX_ROWS &&
        selected == count && complete && strcmp(dtype, "float32") == 0 &&
        strcmp(endianness, "little") == 0 && strcmp(preprocess, FEATURE_PREPROCESS) == 0 &&
        strlen(fingerprint) == 16 && strspn(fingerprint, "0123456789abcdef") == 16 &&
        (!strcmp(split, "train") || !strcmp(split, "val") || !strcmp(split, "test") || !strcmp(split, "all"));
    if (valid) {
        info->count = (size_t)count;
        strcpy(info->split, split);
        strcpy(info->model_fingerprint, fingerprint);
    } else {
        fprintf(stderr, "Invalid or incompatible index manifest in %s.\n", index);
    }
    json_decref(manifest);
    return valid ? 0 : -1;
}

ImageMetadata *index_load_metadata(const char *index, const IndexInfo *info, Shard shard)
{
    FILE *file = open_index_file(index, "metadata.csv", "rb");
    if (!file) {
        return NULL;
    }
    char line[BDD_PATH_CAPACITY + 32];
    ImageMetadata *rows = calloc(shard.count ? shard.count : 1, sizeof(*rows));
    int ok = rows && fgets(line, sizeof(line), file) && strcmp(line, METADATA_HEADER) == 0;
    for (size_t i = 0; ok && i < shard.start + shard.count; ++i) {
        ok = fgets(line, sizeof(line), file) && strchr(line, '\n');
        if (!ok || i < shard.start) {
            continue;
        }
        char *start = strchr(line, ',');
        char *end = start ? strchr(start + 1, ',') : NULL;
        if (!end) {
            ok = 0;
            break;
        }
        *start++ = '\0';
        *end++ = '\0';
        char *end_id;
        char *end_mask;
        errno = 0;
        const unsigned long id = strtoul(line, &end_id, 10);
        const unsigned long mask = strtoul(end, &end_mask, 10);
        ok = !errno && id == i && end_id != line && *end_id == '\0' && end_mask != end &&
             strcmp(end_mask, "\n") == 0 && mask < (1u << BDD_CATEGORY_COUNT) &&
             bdd_image_path_valid(start, info->split);
        if (ok) {
            ImageMetadata *row = &rows[i - shard.start];
            strcpy(row->path, start);
            row->mask = (unsigned int)mask;
        }
    }
    if (ok && shard.start + shard.count == info->count && (fgetc(file) != EOF || ferror(file))) {
        ok = 0;
    }
    fclose(file);
    if (!ok) {
        fputs("Invalid metadata CSV or missing index rows.\n", stderr);
        free(rows);
        return NULL;
    }
    return rows;
}

static int valid_vectors(const float *rows, size_t values)
{
    for (size_t offset = 0; offset < values; offset += FEATURE_DIM) {
        double norm = 0;
        for (size_t j = offset; j < offset + FEATURE_DIM; ++j) {
            norm += (double)rows[j] * rows[j];
        }
        if (!isfinite(norm) || fabs(norm - 1.0) >= 0.001) {
            return 0;
        }
    }
    return 1;
}

float *index_load_embeddings(const char *index, const IndexInfo *info, Shard shard, int load)
{
    FILE *file = open_index_file(index, "embeddings.bin", "rb");
    if (!file) {
        return NULL;
    }
    const size_t values = load ? shard.count * FEATURE_DIM : 0;
    float *rows = malloc((values ? values : 1) * sizeof(*rows));
    struct stat size;
    int ok = rows && fstat(fileno(file), &size) == 0 &&
             size.st_size == (off_t)(info->count * FEATURE_DIM * sizeof(float));
    if (ok && values) {
        ok = fseeko(file, (off_t)(shard.start * FEATURE_DIM * sizeof(float)), SEEK_SET) == 0 &&
             fread(rows, sizeof(float), values, file) == values;
    }
    fclose(file);
    if (!ok || !valid_vectors(rows, values)) {
        fputs("Invalid or unreadable binary embedding index.\n", stderr);
        free(rows);
        return NULL;
    }
    return rows;
}

const float *index_map_embeddings(const char *index, const IndexInfo *info, int validate)
{
    FILE *file = open_index_file(index, "embeddings.bin", "rb");
    if (!file) {
        return NULL;
    }
    const size_t length = info->count * FEATURE_DIM * sizeof(float);
    struct stat size;
    const int fd = fileno(file);
    const int compatible = fstat(fd, &size) == 0 && S_ISREG(size.st_mode) && size.st_size == (off_t)length;
    const void *mapping = compatible ? mmap(NULL, length, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    fclose(file);
    if (mapping == MAP_FAILED) {
        fputs("Cannot map the binary embedding index.\n", stderr);
        return NULL;
    }
    if (validate && !valid_vectors(mapping, info->count * FEATURE_DIM)) {
        index_unmap_embeddings(mapping, info);
        fputs("Invalid normalized embeddings in the binary index.\n", stderr);
        return NULL;
    }
    return mapping;
}

void index_unmap_embeddings(const float *vectors, const IndexInfo *info)
{
    if (vectors) {
        munmap((void *)vectors, info->count * FEATURE_DIM * sizeof(float));
    }
}
