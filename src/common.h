#ifndef COMMON_H_
#define COMMON_H_

#include "ctc_decode.h"

namespace OCR
{

struct Angle
{
    bool is_rot;
    float score;
};

struct OCRResult
{
    OcrBox box;
    Angle angle;
    TextLine line;
};

}   // namespace OCR

#endif  // COMMON_H_
