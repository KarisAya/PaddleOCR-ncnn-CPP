#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

#include "crnn_net.h"
#include "db_net.h"
#include "ocr.h"

struct OcrEngine {
    virtual ~OcrEngine() = default;
    virtual void predict(const std::vector<cv::Mat>& images) = 0;
    OcrResult result{};
};

namespace {

class Detector final : public OcrEngine {
   public:
    explicit Detector(const OCR::DetConfig& config) : model_(config) {
        result.kind = OCR_DETECTION;
    }

    void predict(const std::vector<cv::Mat>& images) override {
        boxes_.resize(images.size());
        detections_.resize(images.size());
        for(size_t i = 0; i < images.size(); ++i) {
            auto& boxes = boxes_[i];
            boxes = model_.Det(images[i]);
            detections_[i] = {static_cast<uint32_t>(boxes.size()), boxes.empty() ? nullptr : boxes.data()};
        }
        result.detections = detections_.empty() ? nullptr : detections_.data();
    }

   private:
    OCR::DBNet model_;
    std::vector<std::vector<OcrBox>> boxes_;
    std::vector<OcrDetection> detections_;
};

class Recognizer final : public OcrEngine {
   public:
    explicit Recognizer(const OCR::RecConfig& config) : model_(config) {
        result.kind = OCR_RECOGNITION;
    }

    void predict(const std::vector<cv::Mat>& images) override {
        storage_ = model_.Rec(images);
        // Take views only after all strings and token vectors have reached their final locations.
        lines_.resize(storage_.size());
        for(size_t i = 0; i < storage_.size(); ++i) {
            const auto& line = storage_[i];
            lines_[i] = {line.text.c_str(), line.score, static_cast<uint32_t>(line.tokens.size()),
                         line.tokens.empty() ? nullptr : line.tokens.data()};
        }
        result.lines = lines_.empty() ? nullptr : lines_.data();
    }

   private:
    OCR::CRNNNet model_;
    std::vector<OCR::TextLine> storage_;
    std::vector<OcrLine> lines_;
};

thread_local char last_error[512]{};

template <typename F>
auto guarded(F call) noexcept -> decltype(call()) {
    last_error[0] = '\0';
    try {
        return call();
    } catch(const std::exception& e) { std::snprintf(last_error, sizeof last_error, "%s", e.what()); } catch(...) {
        std::snprintf(last_error, sizeof last_error, "Unknown OCR error");
    }
    return nullptr;
}

std::filesystem::path model_directory(const char* path) {
    if(!path || !*path) throw std::invalid_argument("Missing model directory");
    return OCR::Utf8Path(path);
}

cv::Mat image_view(const OcrImage& image) {
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    if(!image.data || image.width <= 0 || image.height <= 0 || image.width > limit / 3)
        throw std::invalid_argument("Invalid BGR image");
    const int row_bytes = image.width * 3;
    const int stride = image.stride ? image.stride : row_bytes;
    if(stride < row_bytes || image.height > limit / stride) throw std::invalid_argument("Invalid or oversized BGR image stride");
    // OpenCV's external-buffer constructor takes void*. Both models only read the input.
    return cv::Mat(image.height, image.width, CV_8UC3, const_cast<uint8_t*>(image.data), stride);
}

}  // namespace

OcrEngine* ocr_create_detector(const char* model_dir, int32_t max_side, float threshold) {
    return guarded([&] {
        if(max_side <= 0 || !(threshold >= 0 && threshold <= 1))
            throw std::invalid_argument("Expected max_side > 0 and threshold in [0, 1]");
        OCR::DetConfig config;
        config.model_path = model_directory(model_dir) / "model";
        config.infer_threads = 8;
        config.padding = 0;
        config.max_side_len = max_side;
        config.box_thres = threshold;
        config.bitmap_thres = 0.2f;
        config.unclip_ratio = 1.4f;
        return new Detector(config);
    });
}

OcrEngine* ocr_create_recognizer(const char* model_dir) {
    return guarded([&] {
        const auto dir = model_directory(model_dir);
        OCR::RecConfig config;
        config.model_path = dir / "model";
        config.keys_path = dir / "ppocr_keys.txt";
        config.reco_threads = 8;
        return new Recognizer(config);
    });
}

const OcrResult* ocr_predict(OcrEngine* engine, const OcrImage* images, int32_t count) {
    return guarded([&] {
        if(!engine) throw std::invalid_argument("Missing OCR engine");
        if(count < 0 || (count && !images)) throw std::invalid_argument("Invalid image batch");
        std::vector<cv::Mat> views;
        views.reserve(count);
        for(int32_t i = 0; i < count; ++i) views.push_back(image_view(images[i]));
        engine->predict(views);
        engine->result.count = static_cast<uint32_t>(count);
        return &engine->result;
    });
}

void ocr_destroy(OcrEngine* engine) {
    delete engine;
}

const char* ocr_last_error() {
    return last_error;
}
