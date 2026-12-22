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

typedef struct Engine Engine;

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

typedef struct OcrResult {
    uint32_t count;
    const OcrLine* lines;    /* Same order as the input images. */
} OcrResult;

PPOCR_API Engine* create_engine(const char* path, int detect, int side, float threshold);
PPOCR_API void destroy_engine(Engine* engine);

/* Contiguous BGR8 images, sizes = {height0, width0, height1, width1, ...}.
   Both functions return NULL on error. Results and all nested pointers belong
   to the engine until the next prediction on that engine or its destruction. */
PPOCR_API const char* predict(Engine* engine, int detect, int count, unsigned char** pixels, int* sizes);
PPOCR_API const OcrResult* predict_rec(Engine* engine, int count, unsigned char** pixels, int* sizes);

#ifdef __cplusplus
}
#endif

#undef PPOCR_API
#endif
