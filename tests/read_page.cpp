#include "ocr_test.h"

#include <iostream>

Page read_page(const OcrModel* det, const OcrModel* rec, const OcrImage* image) {
    auto lines = own(ocr_predict(det, rec, image), free_ocr_results, "ocr_predict");
    if (!lines->count || !lines->items) throw std::runtime_error("No text detected in tests/ocr.png");

    std::string text;
    for (uint32_t i = 0; i < lines->count; ++i) {
        const auto& line = lines->items[i];
        if (!(line.score >= 0 && line.score <= 1) || (line.tokens.count && !line.tokens.items))
            throw std::runtime_error("Invalid OCR result at line " + std::to_string(i));
        float previous = -1;
        for (uint32_t j = 0; j < line.tokens.count; ++j) {
            const auto& token = line.tokens.items[j];
            if (!token.character || !*token.character || !(token.score >= 0 && token.score <= 1) ||
                !(token.offset >= 0 && token.offset <= 1 && token.offset > previous))
                throw std::runtime_error("Invalid token at line " + std::to_string(i) + ", index " + std::to_string(j));
            previous = token.offset;
            text += token.character;
        }
        text += '\n';
    }
    std::cout << text;
    // Allow individual handwriting errors without accepting two equally wrong pipelines.
    if (text.find(u8"电力") == std::string::npos && text.find(u8"人工智能") == std::string::npos &&
        text.find(u8"开发者") == std::string::npos)
        throw std::runtime_error("No expected text found in tests/ocr.png");
    return lines;
}
