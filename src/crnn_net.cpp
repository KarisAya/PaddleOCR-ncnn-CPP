#include "crnn_net.h"

#include <algorithm>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace OCR {

static std::vector<std::string> LoadKeys(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open ppocr_keys.txt");
    std::vector<std::string> keys;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find('\0') != std::string::npos) throw std::runtime_error("Unexpected NUL in ppocr_keys.txt");
        keys.push_back(line);
    }
    if (file.bad() || keys.size() < 2) throw std::runtime_error("Invalid ppocr_keys.txt");
    return keys;
}

CRNNNet::CRNNNet(const RecConfig& config)
    : reco_threads_(config.reco_threads), keys_(LoadKeys(config.keys_path)),
      model_(config.model_path, config.infer_threads, config.is_fp16) {}

std::vector<TextLine> CRNNNet::Rec(const std::vector<cv::Mat>& images) const {
    if (images.empty()) return {};
    const int count = static_cast<int>(images.size());
    const int threads = std::min(count, reco_threads_);
    std::vector<TextLine> lines(count);
    std::exception_ptr failure;
    #pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int i = 0; i < count; ++i) {
        try {
            lines[i] = Rec(images[i]);
        } catch (...) {
            // Exceptions must be caught on the OpenMP worker that threw them.
            #pragma omp critical(ocr_rec_failure)
            {
                if (!failure) failure = std::current_exception();
            }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return lines;
}

TextLine CRNNNet::Rec(const cv::Mat& image) const {
    const float ratio = static_cast<float>(target_h_) / image.rows;
    const float width = image.cols * ratio;
    if (width > std::numeric_limits<int>::max() / (target_h_ * 3))
        throw std::invalid_argument("Resized text line is too wide");
    const int rsz_w = std::max(1, static_cast<int>(width));
    auto out = model_.Run(image, rsz_w, target_h_, mean_values_, norm_values_);
    if (static_cast<size_t>(out.w) != keys_.size())
        throw std::runtime_error("Recognition class count does not match ppocr_keys.txt");
    return DecodeCTC(static_cast<const float*>(out.data), out.h, out.w, keys_);
}

}  // namespace OCR
