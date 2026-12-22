#include "model.h"

#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace OCR {

std::filesystem::path Utf8Path(std::string_view path) {
#ifdef __cpp_char8_t
    return std::u8string(path.begin(), path.end());
#else
    return std::filesystem::u8path(path.begin(), path.end());
#endif
}

Model::Model(const std::filesystem::path& stem, int threads, bool fp16) {
    net_.opt.num_threads = threads;
    net_.opt.use_fp16_packed = fp16;
    net_.opt.use_fp16_storage = fp16;
    net_.opt.use_fp16_arithmetic = fp16;

    // path::c_str() selects ncnn's wide filename overloads on Windows.
    auto param = stem;
    auto weights = stem;
    param += ".param";
    weights += ".bin";
    if (net_.load_param(param.c_str()) != 0) throw std::runtime_error("Cannot load model.param");
    if (net_.load_model(weights.c_str()) != 0) throw std::runtime_error("Cannot load model.bin");
}

ncnn::Mat Model::Run(const cv::Mat& image, int width, int height, const float* mean, const float* norm) const {
    ncnn::Mat blob;
    if (image.rows == 1 || image.cols == 1) {
        // ncnn's bilinear resize reads two neighboring source pixels on each axis.
        cv::Mat resized;
        cv::resize(image, resized, cv::Size(width, height));
        blob = ncnn::Mat::from_pixels(resized.data, ncnn::Mat::PIXEL_BGR, width, height);
    } else {
        blob = ncnn::Mat::from_pixels_resize(image.data, ncnn::Mat::PIXEL_BGR, image.cols, image.rows,
                                             static_cast<int>(image.step[0]), width, height);
    }
    if (blob.empty()) throw std::runtime_error("Cannot prepare OCR input");
    blob.substract_mean_normalize(mean, norm);

    auto extractor = net_.create_extractor();
    ncnn::Mat out;
    const auto& inputs = net_.input_indexes();
    const auto& outputs = net_.output_indexes();
    const int input_status = inputs.size() == 1 ? extractor.input(inputs[0], blob) : extractor.input("input", blob);
    if (input_status != 0) throw std::runtime_error("Cannot set OCR model input");
    const int status = outputs.size() == 1 ? extractor.extract(outputs[0], out) : extractor.extract("output", out);
    if (status != 0 || out.empty()) throw std::runtime_error("Cannot extract OCR model output");
    if (out.c != 1 || out.d != 1 || out.elempack != 1 || out.elemsize != sizeof(float))
        throw std::runtime_error("Expected a single-channel float OCR output");
    return out;
}

}  // namespace OCR
