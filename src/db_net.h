#ifndef DB_NET_H_
#define DB_NET_H_

#include "config.h"
#include "model.h"
#include "ocr.h"

#include <cstddef>
#include <vector>

namespace OCR
{

class DBNet
{
public:
    explicit DBNet(const DetConfig &config);

    std::vector<OcrBox> Det(const cv::Mat &image) const;

private:
    DetConfig config_;
    Model model_;

    static inline const int target_stride_{32};
    static inline const size_t max_candidates_{1000};
    static inline const int min_size_{3};
    static inline const float mean_values_[3]{0.485f * 255.0f, 0.456f * 255.0f, 0.406f * 255.0f};
    static inline const float norm_values_[3]{1.0f / 0.229f / 255.0f, 1.0f / 0.224f / 255.0f, 1.0f / 0.225f / 255.0f};

    std::vector<OcrBox> FindBoxesFromBitmap(const cv::Mat &pred, const cv::Mat &bitmap,
        const int img_rows, const int img_cols, const float ratio_rows, const float ratio_cols) const;
};

}   // namespace OCR

#endif  // DB_NET_H_
