#ifndef VISIONX_IMAGE_DECODER_H
#define VISIONX_IMAGE_DECODER_H

#include <stdio.h>

typedef struct {
    unsigned int width;
    unsigned int height;
} ImageSize;

typedef enum {
    JPEG_VALID,
    JPEG_INVALID,
    JPEG_RESOURCE_ERROR
} JpegStatus;

/* Decode every scanline and reject truncated JPEGs and decoder warnings. */
JpegStatus validate_jpeg(FILE *file, ImageSize *size);
/* On success the caller owns width * height tightly packed RGB pixels. */
JpegStatus decode_jpeg_rgb(FILE *file, ImageSize *size, unsigned char **pixels);

#endif
