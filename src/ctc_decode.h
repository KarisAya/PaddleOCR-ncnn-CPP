#ifndef CTC_DECODE_H_
#define CTC_DECODE_H_

#include "ocr.h"

#include <string>
#include <vector>

namespace OCR
{

struct TextLine
{
    std::string text;
    std::vector<OcrToken> tokens;
    // The original JSON API averaged emitted scores before trimming whitespace.
    double legacy_score = 0;
};

TextLine DecodeCTC(const float* scores, int steps, int classes, const std::vector<std::string>& keys);

}  // namespace OCR

#endif
