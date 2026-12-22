#ifndef OCR_MODEL_H_
#define OCR_MODEL_H_

#include <filesystem>
#include <string_view>
#include <net.h>
#include <opencv2/core/mat.hpp>

namespace OCR {

std::filesystem::path Utf8Path(std::string_view path);

class Model {
public:
    Model(const std::filesystem::path& stem, int threads, bool fp16);
    ncnn::Mat Run(const cv::Mat& image, int width, int height, const float* mean, const float* norm) const;

private:
    ncnn::Net net_;
};

}  // namespace OCR

#endif
