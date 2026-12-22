#ifndef PPOCR_NCNN_H
#define PPOCR_NCNN_H

#include <stdint.h>

#ifdef ocr_EXPORTS
#include "ocr_export.h"
#define PPOCR_API OCR_EXPORT
#else
#define PPOCR_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OcrEngine OcrEngine;

typedef struct OcrImage {
    const uint8_t* data;  /* Top-down BGR8, borrowed only during ocr_predict. */
    int32_t width;
    int32_t height;
    int32_t stride;       /* Bytes between rows. Zero means width * 3. */
} OcrImage;

typedef struct OcrPoint {
    int32_t x;
    int32_t y;
} OcrPoint;

typedef struct OcrBox {
    OcrPoint points[4];  /* Top left, top right, bottom right, bottom left. */
    float score;
} OcrBox;

typedef struct OcrDetection {
    uint32_t box_count;
    const OcrBox* boxes;  /* NULL when box_count is zero. */
} OcrDetection;

typedef struct OcrToken {
    uint32_t offset;  /* Byte offset into OcrLine.text (UTF-8). */
    uint32_t length;  /* Byte length, without a terminator. */
    float center;     /* Approximate horizontal CTC position in the input crop, [0, 1]. */
    float score;      /* Score at the first step of this non-blank run. */
} OcrToken;

typedef struct OcrLine {
    const char* text;
    float score;
    uint32_t token_count;
    const OcrToken* tokens;  /* NULL when token_count is zero. */
} OcrLine;

enum OcrResultKind {
    OCR_DETECTION = 1,
    OCR_RECOGNITION = 2
};

typedef struct OcrResult {
    uint32_t kind;   /* OcrResultKind */
    uint32_t count;  /* One entry per input image, in input order. */
    union {
        const OcrDetection* detections;  /* OCR_DETECTION */
        const OcrLine* lines;            /* OCR_RECOGNITION */
    };
} OcrResult;

/* NUL-terminated UTF-8 model directories on every platform. */
PPOCR_API OcrEngine* ocr_create_detector(const char* model_dir, int32_t max_side, float threshold);
PPOCR_API OcrEngine* ocr_create_recognizer(const char* model_dir);
PPOCR_API void ocr_destroy(OcrEngine* engine);

/* Serialize calls on each engine. Results and nested pointers belong to that
   engine until its next prediction or destruction. An empty batch is valid
   and has a NULL array. Creation and prediction return NULL on failure. */
PPOCR_API const OcrResult* ocr_predict(OcrEngine* engine, const OcrImage* images, int32_t count);

/* Read on the calling thread before its next creation or prediction. */
PPOCR_API const char* ocr_last_error(void);

#ifdef __cplusplus
}
#endif

#undef PPOCR_API
#endif
