#ifndef DB_NET_H_
#define DB_NET_H_

#include <filesystem>
#include <vector>

#include "model.h"
#include "ppocr_ncnn.h"

namespace OCR {

bool ValidRect(const RectCorners& rect, cv::Size size);

class DBNet {
   public:
    DBNet(const std::filesystem::path& model_dir, int max_side, float threshold);
    std::vector<DetResult> Det(const cv::Mat& image) const;

   private:
    Model model_;
    int max_side_;
    float threshold_;
};

}  // namespace OCR

#endif
