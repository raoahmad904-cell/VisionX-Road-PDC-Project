#define _POSIX_C_SOURCE 200809L

#include "dataset_manager.h"
#include "image_decoder.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { MAX_FILENAME = 255 };
const char *const bdd_categories[BDD_CATEGORY_COUNT] = {
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign"
};
enum { CATEGORY_COUNT = BDD_CATEGORY_COUNT };

typedef struct {
    char *name;
    char *detail;
    const char *issue;
    unsigned int mask;
} Frame;

typedef struct {
    Frame *frames;
    size_t count;
    size_t capacity;
    size_t records;
} Annotations;

static int valid_filename(const char *name)
{
    if (!name) {
        return 0;
    }
    const size_t length = strlen(name);
    return length > 4 && length <= MAX_FILENAME && name[0] != '.' &&
           strcmp(name + length - 4, ".jpg") == 0 &&
           strspn(name, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") == length;
}

int bdd_image_path_valid(const char *path, const char *split)
{
    char prefix[sizeof("images/100k/train/")];
    if (!path || !split) {
        return 0;
    }
    if (!strcmp(split, "all")) {
        return bdd_image_path_valid(path, "train") || bdd_image_path_valid(path, "val") ||
               bdd_image_path_valid(path, "test");
    }
    if (strcmp(split, "train") && strcmp(split, "val") && strcmp(split, "test")) {
        return 0;
    }
    const size_t count = (size_t)snprintf(prefix, sizeof(prefix), "images/100k/%s/", split);
    return strncmp(path, prefix, count) == 0 && valid_filename(path + count);
}

static int add_exclusion(json_t *excluded, const char *filename, const char *reason, const char *detail)
{
    return json_array_append_new(excluded, json_pack("{s:s?,s:s,s:s*}",
                                 "filename", filename, "reason", reason, "detail", detail));
}

static int category_mask(const char *name)
{
    /* BDD100K's detection config defines aliases and separately lists ignored categories. */
    if (strcmp(name, "person") == 0) {
        name = "pedestrian";
    } else if (strcmp(name, "motor") == 0) {
        name = "motorcycle";
    } else if (strcmp(name, "bike") == 0) {
        name = "bicycle";
    } else if (strcmp(name, "van") == 0 || strcmp(name, "caravan") == 0) {
        name = "car";
    }
    for (int i = 0; i < CATEGORY_COUNT; ++i) {
        if (strcmp(name, bdd_categories[i]) == 0) {
            return 1 << i;
        }
    }
    if (strcmp(name, "other person") == 0 || strcmp(name, "other vehicle") == 0 ||
        strcmp(name, "trailer") == 0) {
        return 0;
    }
    return -1;
}

static int read_frame(Annotations *annotations, json_t *frame, json_t *excluded)
{
    const char *name = json_string_value(json_object_get(frame, "name"));
    if (!valid_filename(name)) {
        return add_exclusion(excluded, name, "invalid_filename", NULL);
    }
    if (annotations->count == annotations->capacity) {
        if (annotations->capacity > SIZE_MAX / sizeof(Frame) / 2) {
            return -1;
        }
        const size_t capacity = annotations->capacity ? 2 * annotations->capacity : 1024;
        Frame *frames = realloc(annotations->frames, capacity * sizeof(*frames));
        if (!frames) {
            return -1;
        }
        annotations->frames = frames;
        annotations->capacity = capacity;
    }

    Frame *entry = &annotations->frames[annotations->count++];
    *entry = (Frame){.name = strdup(name)};
    if (!entry->name) {
        return -1;
    }
    json_t *labels = json_object_get(frame, "labels");
    if (!json_is_array(labels)) {
        entry->issue = "missing_or_invalid_labels";
        return 0;
    }
    size_t i;
    json_t *label;
    json_array_foreach(labels, i, label) {
        const char *category = json_string_value(json_object_get(label, "category"));
        if (!category || !*category) {
            entry->issue = "invalid_category";
            return 0;
        }
        const int mask = category_mask(category);
        if (mask < 0) {
            entry->issue = "unknown_category";
            entry->detail = strdup(category);
            return entry->detail ? 0 : -1;
        }
        entry->mask |= (unsigned int)mask;
    }
    return 0;
}

static int next_token(FILE *file)
{
    int token;
    do {
        token = fgetc(file);
    } while (token == ' ' || token == '\t' || token == '\n' || token == '\r');
    return token;
}

static int load_annotations(FILE *file, Annotations *annotations, json_t *excluded)
{
    if (next_token(file) != '[') {
        fputs("Expected a BDD100K detection JSON array.\n", stderr);
        return -1;
    }
    int token = next_token(file);
    if (token != ']') {
        for (;;) {
            ++annotations->records;
            if (token != '{' || ungetc(token, file) == EOF) {
                fprintf(stderr, "Expected an annotation object at record %zu.\n", annotations->records);
                return -1;
            }
            /* A split can contain millions of labels. Keep only one JSON frame in memory. */
            json_error_t error;
            json_t *frame = json_loadf(file, JSON_DISABLE_EOF_CHECK | JSON_REJECT_DUPLICATES, &error);
            if (!frame) {
                fprintf(stderr, "Could not parse annotation record %zu: %s\n", annotations->records, error.text);
                return -1;
            }
            const int status = read_frame(annotations, frame, excluded);
            json_decref(frame);
            if (status < 0) {
                fputs("Could not allocate annotation records.\n", stderr);
                return -1;
            }
            token = next_token(file);
            if (token == ']') {
                break;
            }
            if (token != ',') {
                fprintf(stderr, "Expected a comma or closing bracket after record %zu.\n", annotations->records);
                return -1;
            }
            token = next_token(file);
        }
    }
    if (next_token(file) != EOF || ferror(file)) {
        fputs("Unexpected trailing data or I/O error in detection annotations.\n", stderr);
        return -1;
    }
    return 0;
}

static int compare_frames(const void *left, const void *right)
{
    return strcmp(((const Frame *)left)->name, ((const Frame *)right)->name);
}

static int image_entry(const struct dirent *entry)
{
    return valid_filename(entry->d_name);
}

static int compare_images(const struct dirent **left, const struct dirent **right)
{
    return strcmp((*left)->d_name, (*right)->d_name);
}

static const char *inspect_image(int directory, const char *name, ImageSize *size, JpegStatus *status,
                                 struct stat *info)
{
    const int fd = openat(directory, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        return errno == ELOOP ? "symlink_image" : "unreadable_image";
    }
    if (fstat(fd, info) < 0 || !S_ISREG(info->st_mode)) {
        close(fd);
        return "not_a_regular_image_file";
    }
    FILE *file = fdopen(fd, "rb");
    if (!file) {
        close(fd);
        return "unreadable_image";
    }
    *status = validate_jpeg(file, size);
    const int read_error = ferror(file);
    fclose(file);
    if (read_error) {
        return "unreadable_image";
    }
    return *status == JPEG_VALID ? NULL : "invalid_jpeg";
}

enum { IMAGE_CHECK_BATCH = 128 };

typedef struct {
    const Frame *frame;
    ImageSize size;
    struct stat source;
    JpegStatus status;
    const char *issue;
} ImageCheck;

static int verify_images(const char *split, int directory, ImageCheck *checks, size_t length, int workers,
                         json_t *selected, json_t *excluded, size_t counts[CATEGORY_COUNT])
{
#pragma omp parallel for schedule(static) if(workers > 1) num_threads(workers)
    for (size_t i = 0; i < length; ++i) {
        ImageCheck *check = &checks[i];
        check->issue = inspect_image(directory, check->frame->name, &check->size, &check->status, &check->source);
    }

    for (size_t i = 0; i < length; ++i) {
        const ImageCheck *check = &checks[i];
        const Frame *frame = check->frame;
        if (check->status == JPEG_RESOURCE_ERROR) {
            fprintf(stderr, "JPEG decoder ran out of memory while reading %s.\n", frame->name);
            return -1;
        }
        if (check->issue) {
            if (add_exclusion(excluded, frame->name, check->issue, NULL) < 0) {
                return -1;
            }
            continue;
        }
        char relative_path[MAX_FILENAME + sizeof("images/100k/train/")];
        snprintf(relative_path, sizeof(relative_path), "images/100k/%s/%s", split, frame->name);
        json_t *row = json_pack("{s:I,s:s,s:i,s:i,s:i,s:I,s:I,s:I}",
            "id", (json_int_t)json_array_size(selected), "relative_path", relative_path,
            "label_mask", (int)frame->mask, "width", (int)check->size.width, "height", (int)check->size.height,
            "source_bytes", (json_int_t)check->source.st_size, "source_mtime", (json_int_t)check->source.st_mtim.tv_sec,
            "source_mtime_ns", (json_int_t)check->source.st_mtim.tv_nsec);
        if (json_array_append_new(selected, row) < 0) {
            return -1;
        }
        for (int label = 0; label < CATEGORY_COUNT; ++label) {
            counts[label] += (frame->mask >> label) & 1u;
        }
    }
    return 0;
}

static int select_images(const char *split, size_t limit, const Annotations *annotations,
                         int directory, struct dirent *const *images, size_t image_count,
                         json_t *selected, json_t *excluded, size_t counts[CATEGORY_COUNT], int workers)
{
    size_t frame_index = 0;
    size_t image_index = 0;
    size_t pending = 0;
    ImageCheck checks[IMAGE_CHECK_BATCH];
    while (frame_index < annotations->count || image_index < image_count) {
        const Frame *frame = frame_index < annotations->count ? &annotations->frames[frame_index] : NULL;
        const char *filename = image_index < image_count ? images[image_index]->d_name : NULL;
        if (!frame || (filename && strcmp(filename, frame->name) < 0)) {
            if (add_exclusion(excluded, filename, "missing_annotation", NULL) < 0) {
                return -1;
            }
            ++image_index;
            continue;
        }

        const size_t first = frame_index++;
        while (frame_index < annotations->count &&
               strcmp(frame->name, annotations->frames[frame_index].name) == 0) {
            ++frame_index;
        }
        const int image_found = filename && strcmp(filename, frame->name) == 0;
        image_index += image_found;
        const char *issue = frame->issue;
        const char *detail = frame->detail;
        if (frame_index - first > 1) {
            issue = "duplicate_annotation";
            detail = NULL;
        } else if (!image_found) {
            issue = "missing_image";
            detail = NULL;
        }

        if (issue) {
            if (add_exclusion(excluded, frame->name, issue, detail) < 0) {
                return -1;
            }
            continue;
        }
        const size_t selected_count = json_array_size(selected);
        if (selected_count == limit) {
            continue;
        }
        checks[pending++] = (ImageCheck){.frame = frame, .status = JPEG_INVALID};
        if (pending == IMAGE_CHECK_BATCH || selected_count + pending == limit) {
            if (verify_images(split, directory, checks, pending, workers, selected, excluded, counts) < 0) {
                return -1;
            }
            pending = 0;
            const size_t validated = json_array_size(selected);
            if (limit >= 10000 && validated / 5000 != selected_count / 5000) {
                fprintf(stderr, "validated %s %zu\n", split, validated);
            }
        }
    }
    return pending ? verify_images(split, directory, checks, pending, workers, selected, excluded, counts) : 0;
}

static char *join_path(const char *root, const char *suffix)
{
    const size_t length = strlen(root) + strlen(suffix) + 2;
    char *path = malloc(length);
    if (path) {
        snprintf(path, length, "%s/%s", root, suffix);
    }
    return path;
}

static json_t *bdd_load_split(const char *root, const char *split, size_t limit, int validation_workers)
{
    char annotation_suffix[sizeof("labels/berkeley_per_image/det_train.json")];
    char image_suffix[sizeof("images/100k/train")];
    snprintf(annotation_suffix, sizeof(annotation_suffix), "labels/det_20/det_%s.json", split);
    snprintf(image_suffix, sizeof(image_suffix), "images/100k/%s", split);
    char *annotation_path = join_path(root, annotation_suffix);
    char *image_path = join_path(root, image_suffix);
    json_t *selected = json_array();
    json_t *excluded = json_array();
    json_t *label_bits = json_object();
    json_t *label_counts = json_object();
    json_t *report = NULL;
    FILE *annotation_file = NULL;
    int directory = -1;
    struct dirent **images = NULL;
    int image_count = 0;
    Annotations annotations = {0};
    if (!annotation_path || !image_path || !selected || !excluded || !label_bits || !label_counts) {
        goto allocation_error;
    }
    annotation_file = fopen(annotation_path, "rb");
    const char *release = "Detection 2020";
    if (!annotation_file && errno == ENOENT) {
        snprintf(annotation_suffix, sizeof(annotation_suffix), "labels/berkeley_per_image/det_%s.json", split);
        char *alternate = join_path(root, annotation_suffix);
        if (!alternate) {
            goto allocation_error;
        }
        FILE *converted = fopen(alternate, "rb");
        if (converted || errno != ENOENT) {
            free(annotation_path);
            annotation_path = alternate;
            annotation_file = converted;
            release = "Berkeley per-image release";
        } else {
            free(alternate);
        }
    }
    if (!annotation_file) {
        fprintf(stderr, "Cannot open %s: %s\n", annotation_path, strerror(errno));
        goto cleanup;
    }
    directory = open(image_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory < 0) {
        fprintf(stderr, "Cannot open %s: %s\n", image_path, strerror(errno));
        goto cleanup;
    }
    image_count = scandir(image_path, &images, image_entry, compare_images);
    if (image_count < 0) {
        fprintf(stderr, "Cannot read %s: %s\n", image_path, strerror(errno));
        goto cleanup;
    }
    if (load_annotations(annotation_file, &annotations, excluded) < 0) {
        goto cleanup;
    }
    if (annotations.count > 1) {
        qsort(annotations.frames, annotations.count, sizeof(Frame), compare_frames);
    }
    size_t counts[CATEGORY_COUNT] = {0};
    if (select_images(split, limit, &annotations, directory, images, (size_t)image_count,
                      selected, excluded, counts, validation_workers) < 0) {
        goto allocation_error;
    }
    for (int i = 0; i < CATEGORY_COUNT; ++i) {
        if (json_object_set_new(label_bits, bdd_categories[i], json_integer(i)) < 0 ||
            json_object_set_new(label_counts, bdd_categories[i], json_integer((json_int_t)counts[i])) < 0) {
            goto allocation_error;
        }
    }
    const size_t selected_count = json_array_size(selected);
    report = json_pack("{s:i,s:s,s:s,s:s,s:s,s:s,s:I,s:I,s:I,s:I,s:b,s:O,s:O,s:O,s:O}",
                       "schema_version", 1, "dataset", "BDD100K", "annotation_release", release,
                       "split", split, "annotation_path", annotation_suffix, "selection", "filename_ascending",
                       "requested_count", (json_int_t)limit, "selected_count", (json_int_t)selected_count,
                       "annotation_records", (json_int_t)annotations.records, "image_files", (json_int_t)image_count,
                       "complete", selected_count == limit, "label_bits", label_bits,
                       "label_counts", label_counts, "selected", selected, "excluded", excluded);
    if (report) {
        goto cleanup;
    }

allocation_error:
    fputs("Could not complete the BDD100K selection report due to a resource error.\n", stderr);
cleanup:
    for (size_t i = 0; i < annotations.count; ++i) {
        free(annotations.frames[i].name);
        free(annotations.frames[i].detail);
    }
    free(annotations.frames);
    for (int i = 0; i < image_count; ++i) {
        free(images[i]);
    }
    free(images);
    if (annotation_file) {
        fclose(annotation_file);
    }
    if (directory >= 0) {
        close(directory);
    }
    free(annotation_path);
    free(image_path);
    json_decref(selected);
    json_decref(excluded);
    json_decref(label_bits);
    json_decref(label_counts);
    return report;
}

static int split_available(const char *root, const char *split)
{
    char suffix[sizeof("labels/berkeley_per_image/det_train.json")];
    snprintf(suffix, sizeof(suffix), "labels/det_20/det_%s.json", split);
    char *path = join_path(root, suffix);
    int available = path && access(path, F_OK) == 0;
    free(path);
    if (available) {
        return 1;
    }
    snprintf(suffix, sizeof(suffix), "labels/berkeley_per_image/det_%s.json", split);
    path = join_path(root, suffix);
    available = path && access(path, F_OK) == 0;
    free(path);
    return available;
}

static json_t *bdd_load_all(const char *root, size_t limit, int validation_workers)
{
    const char *splits[] = {"train", "val", "test"};
    json_t *selected = json_array();
    json_t *excluded = json_array();
    json_t *sources = json_object();
    json_t *summary = NULL;
    size_t counts[CATEGORY_COUNT] = {0};
    json_int_t records = 0;
    json_int_t files = 0;
    if (!selected || !excluded || !sources) {
        goto fail;
    }
    for (size_t s = 0; s < sizeof(splits) / sizeof(splits[0]); ++s) {
        if (json_array_size(selected) == limit) {
            break;
        }
        if (!split_available(root, splits[s])) {
            continue;
        }
        json_t *report = bdd_load_split(root, splits[s], limit - json_array_size(selected), validation_workers);
        if (!report) {
            goto fail;
        }
        const char *release = json_string_value(json_object_get(report, "annotation_release"));
        if (summary && strcmp(release, json_string_value(json_object_get(summary, "annotation_release"))) != 0) {
            fputs("Combined indexes require the same annotation release for all selected splits.\n", stderr);
            json_decref(report);
            goto fail;
        }
        if (!summary) {
            summary = json_incref(report);
        }
        records += json_integer_value(json_object_get(report, "annotation_records"));
        files += json_integer_value(json_object_get(report, "image_files"));
        if (json_object_set(sources, splits[s], json_object_get(report, "annotation_path")) < 0 ||
            json_array_extend(excluded, json_object_get(report, "excluded")) < 0) {
            json_decref(report);
            goto fail;
        }
        size_t i;
        json_t *row;
        json_array_foreach(json_object_get(report, "selected"), i, row) {
            if (json_object_set_new(row, "id", json_integer((json_int_t)json_array_size(selected))) < 0 ||
                json_array_append(selected, row) < 0) {
                json_decref(report);
                goto fail;
            }
        }
        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            counts[i] += (size_t)json_integer_value(json_object_get(json_object_get(report, "label_counts"),
                                                                  bdd_categories[i]));
        }
        json_decref(report);
    }
    if (!summary) {
        fputs("No annotated BDD100K splits are available.\n", stderr);
        goto fail;
    }
    json_t *label_counts = json_object_get(summary, "label_counts");
    for (int i = 0; i < CATEGORY_COUNT; ++i) {
        if (json_object_set_new(label_counts, bdd_categories[i], json_integer((json_int_t)counts[i])) < 0) {
            goto fail;
        }
    }
    if (json_object_set_new(summary, "split", json_string("all")) < 0 ||
        json_object_set_new(summary, "selection", json_string("split_then_filename")) < 0 ||
        json_object_set_new(summary, "selected_count", json_integer((json_int_t)json_array_size(selected))) < 0 ||
        json_object_set_new(summary, "annotation_records", json_integer(records)) < 0 ||
        json_object_set_new(summary, "image_files", json_integer(files)) < 0 ||
        json_object_set_new(summary, "complete", json_boolean(json_array_size(selected) == limit)) < 0 ||
        json_object_set(summary, "selected", selected) < 0 || json_object_set(summary, "excluded", excluded) < 0 ||
        json_object_set(summary, "annotation_paths", sources) < 0) {
        goto fail;
    }
    json_object_del(summary, "annotation_path");
    json_decref(selected);
    json_decref(excluded);
    json_decref(sources);
    return summary;

fail:
    json_decref(summary);
    json_decref(selected);
    json_decref(excluded);
    json_decref(sources);
    return NULL;
}

json_t *bdd_load(const char *root, const char *split, size_t limit, int validation_workers)
{
    if (!root || !*root || !split || !limit || validation_workers < 1 ||
        (strcmp(split, "train") && strcmp(split, "val") && strcmp(split, "test") && strcmp(split, "all"))) {
        fputs("Invalid dataset root, split or selection size.\n", stderr);
        return NULL;
    }
    return !strcmp(split, "all") ? bdd_load_all(root, limit, validation_workers) :
                                   bdd_load_split(root, split, limit, validation_workers);
}
