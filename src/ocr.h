#ifndef PPOCR_NCNN_H
#define PPOCR_NCNN_H

#include <stdint.h>

#ifdef ppocr_ncnn_EXPORTS
#include "ppocr_ncnn_export.h"
#else
#define PPOCR_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OcrModel OcrModel;

typedef struct OcrImage {
    const uint8_t* data; /* Top-down BGR8. Inputs are borrowed only during the call. */
    int32_t width;
    int32_t height;
    int32_t stride; /* Bytes between rows. Zero means width * 3. */
} OcrImage;

typedef struct OcrPoint {
    int32_t x;
    int32_t y;
} OcrPoint;

typedef struct RectCorners {
    OcrPoint points[4]; /* Pixel centers in order: top left, top right, bottom right, bottom left. */
} RectCorners;

typedef struct Token {
    const char* character; /* NUL-terminated UTF-8 dictionary entry. */
    float offset;          /* Center of the CTC run along the text crop, normalized to [0, 1]. */
    float score;           /* Recognition score at the first step of the run. */
} Token;

typedef struct TokenList {
    uint32_t count;
    const Token* items;
} TokenList;

typedef struct DetResult {
    RectCorners corners;
    float score; /* Detection confidence. */
} DetResult;

typedef struct OcrResult {
    RectCorners corners;
    float score; /* Detection confidence, as in DetResult. */
    TokenList tokens;
} OcrResult;

typedef struct DetResultList {
    uint32_t count;
    const DetResult* items;
} DetResultList;

typedef struct OcrImageList {
    uint32_t count;
    const OcrImage* items;
} OcrImageList;

typedef struct OcrResultList {
    uint32_t count;
    const OcrResult* items;
} OcrResultList;

/* Model directories are NUL-terminated UTF-8 paths. Reuse models across calls. */
PPOCR_API OcrModel* ocr_create_detector(const char* model_dir, int32_t max_side, float threshold);
PPOCR_API OcrModel* ocr_create_recognizer(const char* model_dir);
PPOCR_API void destroy_model(OcrModel* model);

/* Each successful call returns an independent list, valid even after model destruction.
   Empty lists have count == 0 and items == NULL. On failure, the function returns NULL.
   Free only the top-level list with its matching function. All free functions accept NULL. */

/* Detect text in the original image. */
PPOCR_API const DetResultList* det_predict(const OcrModel* detector, const OcrImage* image);
PPOCR_API void free_det_results(const DetResultList* results);

/* Rectify the given quadrilaterals in the original image, preserving their order.
   Pass a contiguous array of RectCorners, or NULL when count is zero. */
PPOCR_API const OcrImageList* crop_rects(const RectCorners* rects, uint32_t count, const OcrImage* image);
PPOCR_API void free_images(const OcrImageList* images);

/* Recognize a single cropped text line. Pass a crop here, not the original page. */
PPOCR_API const TokenList* rec_predict(const OcrModel* recognizer, const OcrImage* image);
PPOCR_API void free_tokens(const TokenList* tokens);

/* Detect, rectify and recognize an original image in detection order. */
PPOCR_API const OcrResultList* ocr_predict(const OcrModel* detector, const OcrModel* recognizer, const OcrImage* image);
PPOCR_API void free_ocr_results(const OcrResultList* results);

/* Read on the calling thread before the next creation, prediction or crop. */
PPOCR_API const char* ocr_last_error(void);

#ifdef __cplusplus
}
#endif

#undef PPOCR_API
#endif
