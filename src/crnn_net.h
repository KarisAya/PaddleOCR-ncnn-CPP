#ifndef CRNN_NET_H_
#define CRNN_NET_H_

#include <filesystem>
#include <string>
#include <vector>

#include "ctc_decode.h"
#include "model.h"

namespace OCR {

class CRNNNet {
   public:
    explicit CRNNNet(const std::filesystem::path& model_dir);
    TextLine Rec(const cv::Mat& image) const;
    std::vector<TextLine> Rec(const std::vector<cv::Mat>& images) const;

   private:
    std::vector<std::string> keys_;
    Model model_;

    static inline const int target_h_ = 48;
    static inline const float mean_values_[3]{127.5f, 127.5f, 127.5f};
    static inline const float norm_values_[3]{1.0f / 127.5f, 1.0f / 127.5f, 1.0f / 127.5f};
};

}  // namespace OCR

#endif
