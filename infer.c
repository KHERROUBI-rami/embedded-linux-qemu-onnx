#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include "onnxruntime_c_api.h"

#define WIDTH 64
#define HEIGHT 64
#define CHANNELS 6
#define CLASSES 10

static const char *class_names[CLASSES] = {
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
};
/* adding object detection classes*/
#define DET_WIDTH       320
#define DET_HEIGHT      320
#define DET_CHANNELS    3
#define DET_CLASSES     10
#define DET_ANCHORS     2100
#define DET_CONF_THRESH 0.45f
#define DET_IOU_THRESH  0.45f

static const char *det_class_names[DET_CLASSES] = {
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
};

typedef struct {
    float x1, y1, x2, y2, score;
    int class_id;
    int suppressed;
} Detection;




static void fail_status(
    const OrtApi *api,
    OrtStatus *status,
    const char *where)
{
    if (status != NULL) {
        fprintf(stderr, "%s: %s\n", where, api->GetErrorMessage(status));
        api->ReleaseStatus(status);
    } else {
        fprintf(stderr, "%s\n", where);
    }

    exit(EXIT_FAILURE);
}

#define ORT_CHECK(api, expression)                         \
    do {                                                    \
        OrtStatus *status__ = (expression);                 \
        if (status__ != NULL)                               \
            fail_status((api), status__, #expression);      \
    } while (0)

static int read_full(int fd, void *buffer, size_t size, const char *dev_path)
{
    size_t total = 0;
    char *ptr = (char *)buffer;

    while (total < size) {
        ssize_t count = read(fd, ptr + total, size - total);

        if (count < 0) {
            if (errno == EINTR)
                continue;

            perror(dev_path);;
            return -1;
        }

        if (count == 0)
            break;

        total += (size_t)count;
    }

    return total == size ? 0 : -1;
}

static void softmax(
    const float *logits,
    float *probabilities,
    size_t count)
{
    float maximum = logits[0];
    float sum = 0.0f;

    for (size_t i = 1; i < count; i++) {
        if (logits[i] > maximum)
            maximum = logits[i];
    }

    for (size_t i = 0; i < count; i++) {
        probabilities[i] = expf(logits[i] - maximum);
        sum += probabilities[i];
    }

    for (size_t i = 0; i < count; i++)
        probabilities[i] /= sum;
}

/* the function of object detection and processing*/
static float compute_iou(const Detection *a, const Detection *b)
{
    float ix1 = a->x1 > b->x1 ? a->x1 : b->x1;
    float iy1 = a->y1 > b->y1 ? a->y1 : b->y1;
    float ix2 = a->x2 < b->x2 ? a->x2 : b->x2;
    float iy2 = a->y2 < b->y2 ? a->y2 : b->y2;
    float iw = ix2 - ix1;
    float ih = iy2 - iy1;
    if (iw <= 0.0f || ih <= 0.0f) return 0.0f;
    float inter = iw * ih;
    float area_a = (a->x2 - a->x1) * (a->y2 - a->y1);
    float area_b = (b->x2 - b->x1) * (b->y2 - b->y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

static int compare_dets(const void *a, const void *b)
{
    float diff = ((const Detection *)b)->score - ((const Detection *)a)->score;
    return (diff > 0.0f) - (diff < 0.0f);
}

static void postprocess_detect(const float *output)
{
    Detection *dets = malloc(sizeof(Detection) * DET_ANCHORS);
    if (!dets) { perror("malloc dets"); return; }

    int count = 0;
    for (int i = 0; i < DET_ANCHORS; i++) {
        int best_cls = 0;
        float best_score = output[4 * DET_ANCHORS + i];
        for (int c = 1; c < DET_CLASSES; c++) {
            float s = output[(4 + c) * DET_ANCHORS + i];
            if (s > best_score) { best_score = s; best_cls = c; }
        }
        if (best_score >= DET_CONF_THRESH) {
            float cx = output[0 * DET_ANCHORS + i];
            float cy = output[1 * DET_ANCHORS + i];
            float w  = output[2 * DET_ANCHORS + i];
            float h  = output[3 * DET_ANCHORS + i];
            dets[count++] = (Detection){
                cx - w * 0.5f, cy - h * 0.5f, cx + w * 0.5f, cy + h * 0.5f,
                best_score, best_cls, 0
            };
        }
    }

    qsort(dets, (size_t)count, sizeof(Detection), compare_dets);
    int kept = 0;
    for (int i = 0; i < count; i++) {
        if (dets[i].suppressed) continue;
        kept++;
        for (int j = i + 1; j < count; j++) {
            if (!dets[j].suppressed && dets[i].class_id == dets[j].class_id &&
                compute_iou(&dets[i], &dets[j]) > DET_IOU_THRESH)
                dets[j].suppressed = 1;
        }
    }

    printf("Detections (conf >= %.2f, after NMS): %d\n", DET_CONF_THRESH, kept);
    for (int i = 0; i < count; i++) {
        if (!dets[i].suppressed)
            printf("  - %-15s | conf=%.2f | box=(%.1f, %.1f, %.1f, %.1f)\n",
                   det_class_names[dets[i].class_id], dets[i].score,
                   dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2);
    }
    free(dets);
}








int main(int argc, char *argv[])
{
    const OrtApi *api =
        OrtGetApiBase()->GetApi(ORT_API_VERSION);

    if (api == NULL) {
        fprintf(stderr, "Could not obtain ONNX Runtime API\n");
        return EXIT_FAILURE;
    }


int is_detect = (argc >= 2 && strcmp(argv[1], "detect") == 0);
    if (argc >= 2 && !is_detect && strcmp(argv[1], "classify") != 0) {
        fprintf(stderr, "Usage: %s [classify | detect]\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *dev_path   = is_detect ? "/dev/frame" : "/dev/tile";
    const char *model_path = is_detect ? "/models/yolov8n_visdrone_320_static_int8.onnx"
                                       : "/models/model_int8_static.onnx";
    size_t raw_bytes       = is_detect ? (DET_WIDTH * DET_HEIGHT * DET_CHANNELS)
                                       : (WIDTH * HEIGHT * CHANNELS * sizeof(uint16_t));
    size_t in_elements     = is_detect ? (DET_CHANNELS * DET_HEIGHT * DET_WIDTH)
                                       : (CHANNELS * HEIGHT * WIDTH);
    size_t input_bytes     = in_elements * sizeof(float);

    int dev_fd = open(dev_path, O_RDONLY);
    if (dev_fd < 0) {
        perror(dev_path);
        return EXIT_FAILURE;
    }

    void *raw_buf = malloc(raw_bytes);
    float *input_data = malloc(input_bytes);
    if (!raw_buf || !input_data) {
        perror("malloc");
        free(raw_buf);
        free(input_data);
        close(dev_fd);
        return EXIT_FAILURE;
    }

if (read_full(dev_fd, raw_buf, raw_bytes, dev_path) != 0) {
        fprintf(stderr, "Could not read %zu bytes from %s\n", raw_bytes, dev_path);
        free(raw_buf);
        free(input_data);
        close(dev_fd);
        return EXIT_FAILURE;
    }
    close(dev_fd);

    if (is_detect) {
        const uint8_t *hwc = (const uint8_t *)raw_buf;
        for (int row = 0; row < DET_HEIGHT; row++)
            for (int col = 0; col < DET_WIDTH; col++)
                for (int ch = 0; ch < DET_CHANNELS; ch++)
                    input_data[(size_t)ch * DET_HEIGHT * DET_WIDTH + (size_t)row * DET_WIDTH + col] =
                        (float)hwc[((size_t)row * DET_WIDTH + col) * DET_CHANNELS + ch] / 255.0f;
    } else {
        const uint16_t *hwc = (const uint16_t *)raw_buf;
        for (int row = 0; row < HEIGHT; row++)
            for (int col = 0; col < WIDTH; col++)
                for (int band = 0; band < CHANNELS; band++)
                    input_data[(size_t)band * HEIGHT * WIDTH + (size_t)row * WIDTH + col] =
                        (float)hwc[((size_t)row * WIDTH + col) * CHANNELS + band] / 10000.0f;
    }
    free(raw_buf);






    OrtEnv *env = NULL;
    OrtSessionOptions *session_options = NULL;
    OrtSession *session = NULL;
    OrtMemoryInfo *memory_info = NULL;
    OrtValue *input_tensor = NULL;
    OrtValue *output_tensor = NULL;
    OrtAllocator *allocator = NULL;

    ORT_CHECK(
        api,
        api->CreateEnv(
            ORT_LOGGING_LEVEL_WARNING,
            "arm-lab",
            &env));

    ORT_CHECK(
        api,
        api->CreateSessionOptions(
            &session_options));

    ORT_CHECK(
        api,
        api->SetIntraOpNumThreads(
            session_options,
            1));

    ORT_CHECK(
        api,
        api->SetInterOpNumThreads(
            session_options,
            1));

    ORT_CHECK(
        api,
        api->CreateSession(
            env,
            model_path,
            session_options,
            &session));

    ORT_CHECK(
        api,
        api->CreateCpuMemoryInfo(
            OrtArenaAllocator,
            OrtMemTypeDefault,
            &memory_info));

    int64_t input_shape[4] = {
        1,
        is_detect ? DET_CHANNELS : CHANNELS,
        is_detect ? DET_HEIGHT   : HEIGHT,
        is_detect ? DET_WIDTH    : WIDTH
    };

    ORT_CHECK(
        api,
        api->CreateTensorWithDataAsOrtValue(
            memory_info,
            input_data,
            input_bytes,
            input_shape,
            4,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &input_tensor));

    ORT_CHECK(
        api,
        api->GetAllocatorWithDefaultOptions(
            &allocator));

    char *input_name = NULL;
    char *output_name = NULL;

    ORT_CHECK(
        api,
        api->SessionGetInputName(
            session,
            0,
            allocator,
            &input_name));

    ORT_CHECK(
        api,
        api->SessionGetOutputName(
            session,
            0,
            allocator,
            &output_name));

    /*
     * Run expects arrays of:
     *
     *   const char * const *
     */
    const char *input_names[] = {
        input_name
    };

    const char *output_names[] = {
        output_name
    };

    const OrtValue *inputs[] = {
        input_tensor
    };

    OrtValue *outputs[] = {
        NULL
    };

    ORT_CHECK(
        api,
        api->Run(
            session,
            NULL,
            input_names,
            inputs,
            1,
            output_names,
            1,
            outputs));

    output_tensor = outputs[0];

    float *logits = NULL;

    ORT_CHECK(
        api,
        api->GetTensorMutableData(
            output_tensor,
            (void **)&logits));
            
      if (is_detect) {
       	 postprocess_detect(logits);
    } else {

    float probabilities[CLASSES];

    softmax(
        logits,
        probabilities,
        CLASSES);

    int best_index = 0;

    for (int i = 1; i < CLASSES; i++) {
        if (probabilities[i] > probabilities[best_index])
            best_index = i;
    }

    printf(
        "Prediction: %s (%.2f%%)\n",
        class_names[best_index],
        probabilities[best_index] * 100.0f);

    printf("All probabilities:\n");

    for (int i = 0; i < CLASSES; i++) {
        printf(
            "  %-24s %.2f%%\n",
            class_names[i],
            probabilities[i] * 100.0f);
    }
    }
    /*
     * Free the input/output name strings.
     * AllocatorFree returns an OrtStatus in this API version,
     * so its return value must be checked.
     */
    ORT_CHECK(
        api,
        api->AllocatorFree(
            allocator,
            input_name));

    ORT_CHECK(
        api,
        api->AllocatorFree(
            allocator,
            output_name));

    api->ReleaseValue(output_tensor);
    api->ReleaseValue(input_tensor);
    api->ReleaseMemoryInfo(memory_info);
    api->ReleaseSession(session);
    api->ReleaseSessionOptions(session_options);
    api->ReleaseEnv(env);
	free(input_data);
    return EXIT_SUCCESS;
}
