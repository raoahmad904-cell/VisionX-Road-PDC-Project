#ifndef VISIONX_FEATURE_EXTRACTOR_H
#define VISIONX_FEATURE_EXTRACTOR_H

#include <stdint.h>

enum { FEATURE_DIM = 1280 };
#define FEATURE_PREPROCESS "mobilenetv2-imagenet-rgb-bilinear-crop224-v1"

typedef struct FeatureEncoder FeatureEncoder;

FeatureEncoder *feature_open(const char *model_path);
uint64_t feature_fingerprint(const FeatureEncoder *encoder);
int feature_encode(FeatureEncoder *encoder, const char *image_path, float output[FEATURE_DIM]);
void feature_close(FeatureEncoder *encoder);

#endif
