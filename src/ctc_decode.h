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
    float score = 0;  // Mean of emitted scores before trimming whitespace.
};

TextLine DecodeCTC(const float* scores, int steps, int classes, const std::vector<std::string>& keys);

}  // namespace OCR

#endif
