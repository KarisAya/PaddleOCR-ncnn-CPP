#ifndef CRNN_NET_H_
#define CRNN_NET_H_

#include "config.h"
#include "ctc_decode.h"
#include "model.h"

#include <string>
#include <vector>

namespace OCR
{

class CRNNNet
{
public:
    explicit CRNNNet(const RecConfig &config);

    std::vector<TextLine> Rec(const std::vector<cv::Mat> &text_images) const;

private:
    int reco_threads_;
    std::vector<std::string> keys_;
    Model model_;

    static inline const int target_h_ = 48;
    static inline const float mean_values_[3]{127.5f, 127.5f, 127.5f};
    static inline const float norm_values_[3]{1.0f / 127.5f, 1.0f / 127.5f, 1.0f / 127.5f};

    TextLine Rec(const cv::Mat &text_image) const;
};

}   // namespace OCR

#endif  // CRNN_NET_H_
