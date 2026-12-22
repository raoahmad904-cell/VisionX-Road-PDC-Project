#include "image_decoder.h"

#include <jerror.h>
#include <jpeglib.h>
#include <setjmp.h>
#include <stdlib.h>

typedef struct {
    struct jpeg_error_mgr manager;
    jmp_buf recover;
    unsigned char *pixels;
} DecoderError;

static void jpeg_fail(j_common_ptr decoder)
{
    DecoderError *error = (DecoderError *)decoder->err;
    longjmp(error->recover, 1);
}

static void jpeg_message(j_common_ptr decoder, int level)
{
    if (level < 0) {
        jpeg_fail(decoder);
    }
}

static JpegStatus decode_jpeg(FILE *file, ImageSize *size, unsigned char **pixels)
{
    enum { MAX_DIMENSION = 8192, MAX_PIXELS = 16777216 };
    struct jpeg_decompress_struct *decoder = calloc(1, sizeof(*decoder));
    DecoderError *error = calloc(1, sizeof(*error));
    if (!decoder || !error) {
        free(decoder);
        free(error);
        return JPEG_RESOURCE_ERROR;
    }

    decoder->err = jpeg_std_error(&error->manager);
    error->manager.error_exit = jpeg_fail;
    error->manager.emit_message = jpeg_message;
    JpegStatus result = JPEG_INVALID;
    if (setjmp(error->recover)) {
        if (error->manager.msg_code == JERR_OUT_OF_MEMORY) {
            result = JPEG_RESOURCE_ERROR;
        }
        goto cleanup;
    }

    jpeg_create_decompress(decoder);
    jpeg_stdio_src(decoder, file);
    if (jpeg_read_header(decoder, TRUE) != JPEG_HEADER_OK ||
        decoder->image_width == 0 || decoder->image_height == 0 ||
        decoder->image_width > MAX_DIMENSION || decoder->image_height > MAX_DIMENSION ||
        decoder->image_width > MAX_PIXELS / decoder->image_height) {
        goto cleanup;
    }

    decoder->out_color_space = JCS_RGB;
    jpeg_start_decompress(decoder);
    const JDIMENSION stride = decoder->output_width * decoder->output_components;
    JSAMPROW output_row = NULL;
    if (pixels) {
        error->pixels = malloc((size_t)stride * decoder->output_height);
        if (!error->pixels) {
            result = JPEG_RESOURCE_ERROR;
            goto cleanup;
        }
    } else {
        output_row = decoder->mem->alloc_sarray((j_common_ptr)decoder, JPOOL_IMAGE, stride, 1)[0];
    }
    while (decoder->output_scanline < decoder->output_height) {
        if (pixels) {
            output_row = error->pixels + (size_t)decoder->output_scanline * stride;
        }
        if (jpeg_read_scanlines(decoder, &output_row, 1) != 1) {
            goto cleanup;
        }
    }
    if (jpeg_finish_decompress(decoder)) {
        size->width = decoder->output_width;
        size->height = decoder->output_height;
        if (pixels) {
            *pixels = error->pixels;
            error->pixels = NULL;
        }
        result = JPEG_VALID;
    }

cleanup:
    jpeg_destroy_decompress(decoder);
    free(error->pixels);
    free(error);
    free(decoder);
    return result;
}

JpegStatus validate_jpeg(FILE *file, ImageSize *size)
{
    return decode_jpeg(file, size, NULL);
}

JpegStatus decode_jpeg_rgb(FILE *file, ImageSize *size, unsigned char **pixels)
{
    *pixels = NULL;
    return decode_jpeg(file, size, pixels);
}
