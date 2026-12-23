#include "ocr_test.h"

#include <cmath>
#include <cstring>
#include <vector>

static bool close_enough(float a, float b) {
    return std::abs(a - b) <= 1e-5f;
}

void read_lines(const OcrModel* det, const OcrModel* rec, const OcrImage* image, const OcrResultList& expected) {
    auto boxes = own(det_predict(det, image), free_det_results, "det_predict");
    if (boxes->count != expected.count || !boxes->items) throw std::runtime_error("Detection count mismatch");
    std::vector<RectCorners> rects;
    for (uint32_t i = 0; i < boxes->count; ++i) {
        const auto& box = boxes->items[i];
        const auto& line = expected.items[i];
        if (!close_enough(box.score, line.score))
            throw std::runtime_error("Detection score mismatch at line " + std::to_string(i));
        for (int j = 0; j < 4; ++j) {
            const auto& a = box.corners.points[j];
            const auto& b = line.corners.points[j];
            if (a.x != b.x || a.y != b.y)
                throw std::runtime_error("Corner mismatch at line " + std::to_string(i));
        }
        rects.push_back(box.corners);
    }

    auto crops = own(crop_rects(rects.data(), boxes->count, image), free_images, "crop_rects");
    if (crops->count != boxes->count || !crops->items) throw std::runtime_error("Crop count mismatch");
    for (uint32_t i = 0; i < crops->count; ++i) {
        auto tokens = own(rec_predict(rec, &crops->items[i]), free_tokens, "rec_predict");
        const auto& reference = expected.items[i].tokens;
        if (tokens->count != reference.count || (tokens->count && !tokens->items))
            throw std::runtime_error("Token count mismatch at line " + std::to_string(i));
        for (uint32_t j = 0; j < tokens->count; ++j) {
            const auto& a = tokens->items[j];
            const auto& b = reference.items[j];
            if (!a.character || std::strcmp(a.character, b.character) != 0 ||
                !close_enough(a.offset, b.offset) || !close_enough(a.score, b.score))
                throw std::runtime_error("Token mismatch at line " + std::to_string(i) + ", index " + std::to_string(j));
        }
    }
}
