#ifndef OCR_MODEL_H_
#define OCR_MODEL_H_

#include <net.h>

#include <filesystem>
#include <opencv2/core/mat.hpp>

namespace OCR {

class Model {
   public:
    Model(const std::filesystem::path& model_dir, int threads);
    ncnn::Mat Run(const cv::Mat& image, int width, int height, const float* mean, const float* norm) const;

   private:
    ncnn::Net net_;
};

}  // namespace OCR

#endif
