#ifndef CTC_DECODE_H_
#define CTC_DECODE_H_

#include <string>
#include <vector>

namespace OCR {

struct DecodedToken {
    std::string character;
    float offset;
    float score;
};

using TextLine = std::vector<DecodedToken>;

TextLine DecodeCTC(const float* scores, int steps, int classes, const std::vector<std::string>& keys);

}  // namespace OCR

#endif
