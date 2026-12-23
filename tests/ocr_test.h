#pragma once

#include <memory>
#include <stdexcept>
#include <string>

#include "ppocr_ncnn.h"

template <typename T>
auto own(T* value, void (*release)(T*), const char* operation) {
    if (!value) throw std::runtime_error(std::string(operation) + ": " + ocr_last_error());
    return std::unique_ptr<T, decltype(release)>(value, release);
}

using Page = std::unique_ptr<const OcrResultList, decltype(&free_ocr_results)>;

Page read_page(const OcrModel* det, const OcrModel* rec, const OcrImage* image);
void read_lines(const OcrModel* det, const OcrModel* rec, const OcrImage* image, const OcrResultList& expected);
