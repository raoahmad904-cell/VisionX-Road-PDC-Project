#include "feature_extractor.h"
#include "image_decoder.h"

#include <math.h>
#include <onnxruntime_c_api.h>
#include <stdlib.h>
#include <string.h>

enum { INPUT_SIDE = 224, RESIZE_SHORT_SIDE = 256, INPUT_VALUES = 3 * INPUT_SIDE * INPUT_SIDE };

struct FeatureEncoder {
    const OrtApi *api;
    OrtEnv *env;
    OrtSession *session;
    OrtMemoryInfo *memory;
    OrtAllocator *allocator;
    char *input_name;
    char *output_name;
    unsigned char *model;
    uint64_t fingerprint;
    float input[INPUT_VALUES];
};

static int check_status(const OrtApi *api, OrtStatus *status)
{
    if (!status) {
        return 0;
    }
    fprintf(stderr, "ONNX Runtime: %s\n", api->GetErrorMessage(status));
    api->ReleaseStatus(status);
    return -1;
}

static size_t load_model(FeatureEncoder *encoder, const char *path)
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return 0;
    }
    size_t size = 0;
    if (fseek(file, 0, SEEK_END) == 0) {
        const long length = ftell(file);
        if (length > 0 && length <= 128 * 1024 * 1024 && fseek(file, 0, SEEK_SET) == 0) {
            encoder->model = malloc((size_t)length);
            if (encoder->model && fread(encoder->model, 1, (size_t)length, file) == (size_t)length) {
                size = (size_t)length;
            }
        }
    }
    fclose(file);
    if (size == 0) {
        fprintf(stderr, "Cannot load model %s. Expected a readable ONNX file under 128 MiB.\n", path);
    }
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        hash = (hash ^ encoder->model[i]) * UINT64_C(1099511628211);
    }
    encoder->fingerprint = hash;
    return size;
}

static int validate_tensor(const FeatureEncoder *encoder, int input)
{
    const OrtApi *api = encoder->api;
    OrtTypeInfo *info = NULL;
    const OrtTensorTypeAndShapeInfo *tensor = NULL;
    ONNXTensorElementDataType element;
    int64_t shape[4];
    size_t dimensions;
    int valid = 0;
    OrtStatus *status = input ? api->SessionGetInputTypeInfo(encoder->session, 0, &info)
                              : api->SessionGetOutputTypeInfo(encoder->session, 0, &info);
    if (check_status(api, status) == 0 &&
        check_status(api, api->CastTypeInfoToTensorInfo(info, &tensor)) == 0 && tensor &&
        check_status(api, api->GetTensorElementType(tensor, &element)) == 0 &&
        check_status(api, api->GetDimensionsCount(tensor, &dimensions)) == 0 &&
        dimensions >= 2 && dimensions <= 4 &&
        check_status(api, api->GetDimensions(tensor, shape, dimensions)) == 0) {
        const int correct_type = element == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                                 (shape[0] == 1 || shape[0] == -1);
        const int input_shape = dimensions == 4 && shape[1] == 3 &&
                                shape[2] == INPUT_SIDE && shape[3] == INPUT_SIDE;
        const int output_shape = shape[1] == FEATURE_DIM &&
                                 (dimensions == 2 || (dimensions == 4 && shape[2] == 1 && shape[3] == 1));
        valid = correct_type && (input ? input_shape : output_shape);
    }
    api->ReleaseTypeInfo(info);
    return valid;
}

FeatureEncoder *feature_open(const char *model_path)
{
    FeatureEncoder *encoder = calloc(1, sizeof(*encoder));
    if (!encoder) {
        fputs("Cannot allocate the image encoder.\n", stderr);
        return NULL;
    }
    const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    encoder->api = api;
    OrtSessionOptions *options = NULL;
    if (!api) {
        fputs("Incompatible ONNX Runtime C library.\n", stderr);
        free(encoder);
        return NULL;
    }
    const size_t model_size = load_model(encoder, model_path);
    if (!model_size ||
        check_status(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "visionx", &encoder->env)) < 0 ||
        check_status(api, api->DisableTelemetryEvents(encoder->env)) < 0 ||
        check_status(api, api->CreateSessionOptions(&options)) < 0 ||
        check_status(api, api->SetIntraOpNumThreads(options, 1)) < 0 ||
        check_status(api, api->SetInterOpNumThreads(options, 1)) < 0 ||
        check_status(api, api->CreateSessionFromArray(encoder->env, encoder->model, model_size,
                                                      options, &encoder->session)) < 0 ||
        check_status(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &encoder->memory)) < 0 ||
        check_status(api, api->GetAllocatorWithDefaultOptions(&encoder->allocator)) < 0) {
        goto fail;
    }
    size_t inputs;
    size_t outputs;
    if (check_status(api, api->SessionGetInputCount(encoder->session, &inputs)) < 0 ||
        check_status(api, api->SessionGetOutputCount(encoder->session, &outputs)) < 0 ||
        inputs != 1 || outputs != 1 || !validate_tensor(encoder, 1) || !validate_tensor(encoder, 0)) {
        fputs("Model must expose float32 [1,3,224,224] input and a 1280-value pooled feature output.\n", stderr);
        goto fail;
    }
    if (check_status(api, api->SessionGetInputName(encoder->session, 0, encoder->allocator,
                                                  &encoder->input_name)) < 0 ||
        check_status(api, api->SessionGetOutputName(encoder->session, 0, encoder->allocator,
                                                   &encoder->output_name)) < 0) {
        goto fail;
    }
    api->ReleaseSessionOptions(options);
    return encoder;

fail:
    api->ReleaseSessionOptions(options);
    feature_close(encoder);
    return NULL;
}

static void preprocess(const unsigned char *rgb, ImageSize size, float *input)
{
    const float mean[] = {0.485f, 0.456f, 0.406f};
    const float std[] = {0.229f, 0.224f, 0.225f};
    const unsigned int short_side = size.width < size.height ? size.width : size.height;
    const double scale = (double)short_side / RESIZE_SHORT_SIDE;
    for (int y = 0; y < INPUT_SIDE; ++y) {
        const double yi = (size.height - 1) * 0.5 + (y - (INPUT_SIDE - 1) * 0.5) * scale;
        const unsigned int y0 = (unsigned int)yi;
        const unsigned int y1 = y0 + (y0 + 1 < size.height);
        const float dy = (float)(yi - y0);
        for (int x = 0; x < INPUT_SIDE; ++x) {
            const double xi = (size.width - 1) * 0.5 + (x - (INPUT_SIDE - 1) * 0.5) * scale;
            const unsigned int x0 = (unsigned int)xi;
            const unsigned int x1 = x0 + (x0 + 1 < size.width);
            const float dx = (float)(xi - x0);
            for (int c = 0; c < 3; ++c) {
                const float a = rgb[3 * (y0 * size.width + x0) + c];
                const float b = rgb[3 * (y0 * size.width + x1) + c];
                const float d = rgb[3 * (y1 * size.width + x0) + c];
                const float e = rgb[3 * (y1 * size.width + x1) + c];
                const float rgb_value = (a + (b - a) * dx) * (1 - dy) + (d + (e - d) * dx) * dy;
                input[(c * INPUT_SIDE + y) * INPUT_SIDE + x] = (rgb_value / 255.0f - mean[c]) / std[c];
            }
        }
    }
}

int feature_encode(FeatureEncoder *encoder, const char *image_path, float output[FEATURE_DIM])
{
    FILE *file = fopen(image_path, "rb");
    if (!file) {
        perror(image_path);
        return -1;
    }
    ImageSize size;
    unsigned char *rgb;
    const JpegStatus decode = decode_jpeg_rgb(file, &size, &rgb);
    fclose(file);
    if (decode != JPEG_VALID) {
        fprintf(stderr, "Cannot decode JPEG image: %s\n", image_path);
        return -1;
    }
    preprocess(rgb, size, encoder->input);
    free(rgb);

    const OrtApi *api = encoder->api;
    OrtValue *input = NULL;
    OrtValue *features = NULL;
    OrtTensorTypeAndShapeInfo *info = NULL;
    const int64_t shape[] = {1, 3, INPUT_SIDE, INPUT_SIDE};
    const char *input_name = encoder->input_name;
    const char *output_name = encoder->output_name;
    const OrtValue *input_value;
    size_t values;
    void *data = NULL;
    int result = -1;
    if (check_status(api, api->CreateTensorWithDataAsOrtValue(encoder->memory, encoder->input,
                        sizeof(encoder->input), shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input)) < 0) {
        goto cleanup;
    }
    input_value = input;
    if (check_status(api, api->Run(encoder->session, NULL, &input_name, &input_value, 1,
                                   &output_name, 1, &features)) < 0 ||
        check_status(api, api->GetTensorTypeAndShape(features, &info)) < 0 ||
        check_status(api, api->GetTensorShapeElementCount(info, &values)) < 0 ||
        values != FEATURE_DIM ||
        check_status(api, api->GetTensorMutableData(features, &data)) < 0) {
        fputs("Could not read the pooled output from the encoder.\n", stderr);
        goto cleanup;
    }
    const float *pooled = data;
    double squares = 0;
    for (int i = 0; i < FEATURE_DIM; ++i) {
        squares += (double)pooled[i] * pooled[i];
    }
    if (!isfinite(squares) || squares <= 1e-24) {
        fputs("Encoder returned a non-finite or zero-norm embedding.\n", stderr);
        goto cleanup;
    }
    const double norm = sqrt(squares);
    for (int i = 0; i < FEATURE_DIM; ++i) {
        output[i] = (float)(pooled[i] / norm);
    }
    result = 0;

cleanup:
    api->ReleaseTensorTypeAndShapeInfo(info);
    api->ReleaseValue(features);
    api->ReleaseValue(input);
    return result;
}

uint64_t feature_fingerprint(const FeatureEncoder *encoder)
{
    return encoder->fingerprint;
}

void feature_close(FeatureEncoder *encoder)
{
    if (encoder) {
        if (encoder->allocator) {
            encoder->allocator->Free(encoder->allocator, encoder->input_name);
            encoder->allocator->Free(encoder->allocator, encoder->output_name);
        }
        encoder->api->ReleaseMemoryInfo(encoder->memory);
        encoder->api->ReleaseSession(encoder->session);
        encoder->api->ReleaseEnv(encoder->env);
        free(encoder->model);
        free(encoder);
    }
}
