#include "dataset_manager.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(FILE *out)
{
    fputs("Usage: visionx-dataset --dataset ROOT [--split train|val|test|all] [--limit COUNT]\n", out);
}

int main(int argc, char **argv)
{
    const char *root = NULL;
    const char *split = "train";
    size_t limit = 5000;
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        usage(stdout);
        return EXIT_SUCCESS;
    }

    for (int arg = 1; arg + 1 < argc; arg += 2) {
        const char *option = argv[arg];
        const char *value = argv[arg + 1];
        if (strcmp(option, "--dataset") == 0 && *value) {
            root = value;
        } else if (strcmp(option, "--split") == 0 &&
                   (!strcmp(value, "train") || !strcmp(value, "val") || !strcmp(value, "test") || !strcmp(value, "all"))) {
            split = value;
        } else if (strcmp(option, "--limit") == 0) {
            char *end;
            errno = 0;
            unsigned long value_long = strtoul(value, &end, 10);
            if (*value < '0' || *value > '9' || *end || errno || value_long < 1 || value_long > 100000) {
                fputs("--limit must be an integer from 1 to 100000.\n", stderr);
                return 2;
            }
            limit = value_long;
        } else {
            usage(stderr);
            return 2;
        }
    }
    if (!root || argc % 2 == 0) {
        usage(stderr);
        return 2;
    }

    json_t *report = bdd_load(root, split, limit, 1);
    if (!report) {
        return EXIT_FAILURE;
    }
    const int complete = json_is_true(json_object_get(report, "complete"));
    if (json_dumpf(report, stdout, JSON_INDENT(2)) < 0 || putchar('\n') == EOF || fflush(stdout) == EOF) {
        fputs("Could not write dataset report to stdout.\n", stderr);
        json_decref(report);
        return EXIT_FAILURE;
    }
    if (!complete) {
        fprintf(stderr, "Insufficient valid images in %s: selected %zu of %zu requested.\n",
                split, json_array_size(json_object_get(report, "selected")), limit);
    }
    json_decref(report);
    return complete ? EXIT_SUCCESS : EXIT_FAILURE;
}
