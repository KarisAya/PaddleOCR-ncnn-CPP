#include "ppocr_ncnn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "crnn_net.h"
#include "db_net.h"

struct OcrModel {
    using Network = std::variant<OCR::DBNet, OCR::CRNNNet>;
    Network network;
};

namespace {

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
    return std::filesystem::u8path(path);
}

template <typename Net>
const Net& network(const OcrModel* model) {
    if(!model) throw std::invalid_argument("Missing OCR model");
    const auto* net = std::get_if<Net>(&model->network);
    if(!net) throw std::invalid_argument("Incorrect OCR model type");
    return *net;
}

cv::Mat image_view(const OcrImage* image) {
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    if(!image || !image->data || image->width <= 0 || image->height <= 0 || image->width > limit / 3)
        throw std::invalid_argument("Invalid BGR image");
    const int row_bytes = image->width * 3;
    const int stride = image->stride ? image->stride : row_bytes;
    if(stride < row_bytes || image->height > limit / stride) throw std::invalid_argument("Invalid or oversized BGR image stride");
    // OpenCV requires void* for external buffers. All operations read the input only.
    return cv::Mat(image->height, image->width, CV_8UC3, const_cast<uint8_t*>(image->data), stride);
}

cv::Mat crop(const cv::Mat& page, const RectCorners& rect) {
    if(!OCR::ValidRect(rect, page.size())) throw std::invalid_argument("Invalid text quadrilateral");
    cv::Point2f p[4];
    for(int i = 0; i < 4; ++i) p[i] = cv::Point2f(static_cast<float>(rect.points[i].x), static_cast<float>(rect.points[i].y));

    // Include both endpoint pixels. A full-image rectangle retains the original size.
    const int width = cvRound(std::max(cv::norm(p[1] - p[0]), cv::norm(p[2] - p[3]))) + 1;
    const int height = cvRound(std::max(cv::norm(p[3] - p[0]), cv::norm(p[2] - p[1]))) + 1;
    if(width < 2 || height < 2 || width > std::numeric_limits<int32_t>::max() / 3 / height)
        throw std::invalid_argument("Invalid text crop size");
    const float right = static_cast<float>(width - 1);
    const float bottom = static_cast<float>(height - 1);
    const cv::Point2f dst[] = {{0, 0}, {right, 0}, {right, bottom}, {0, bottom}};
    cv::Mat result;
    cv::warpPerspective(page, result, cv::getPerspectiveTransform(p, dst), cv::Size(width, height), cv::INTER_LINEAR,
                        cv::BORDER_REPLICATE);
    return result;
}

// The public C list is a view into its private C++ owner. Size storage once,
// before taking any pointers. Each matching free function deletes the owner.
template <typename List, typename Item>
struct OwnedList : List {
    std::vector<Item> entries;

    explicit OwnedList(std::vector<Item> values) : entries(std::move(values)) {
        this->count = static_cast<uint32_t>(entries.size());
        this->items = entries.empty() ? nullptr : entries.data();
    }
    explicit OwnedList(std::size_t count) : OwnedList(std::vector<Item>(count)) {}
};

using Detections = OwnedList<DetResultList, DetResult>;

struct Crops final : OwnedList<OcrImageList, OcrImage> {
    std::vector<cv::Mat> images;

    Crops(const cv::Mat& page, const RectCorners* rects, uint32_t count) : OwnedList(count), images(count) {
        for(uint32_t i = 0; i < count; ++i) {
            auto& image = images[i];
            image = crop(page, rects[i]);
            entries[i] = {image.data, image.cols, image.rows, static_cast<int32_t>(image.step[0])};
        }
    }
};

struct Tokens final : OwnedList<TokenList, Token> {
    OCR::TextLine labels;

    explicit Tokens(OCR::TextLine line) : OwnedList(line.size()), labels(std::move(line)) {
        for(std::size_t i = 0; i < labels.size(); ++i) {
            const auto& label = labels[i];
            entries[i] = {label.character.c_str(), label.offset, label.score};
        }
    }
};

struct Results final : OwnedList<OcrResultList, OcrResult> {
    std::vector<Tokens> tokens;

    Results(const std::vector<DetResult>& boxes, std::vector<OCR::TextLine> lines) : OwnedList(boxes.size()) {
        tokens.reserve(lines.size());
        for(std::size_t i = 0; i < boxes.size(); ++i) {
            tokens.emplace_back(std::move(lines[i]));
            entries[i] = {boxes[i].corners, boxes[i].score, tokens.back()};
        }
    }
};

}  // namespace

OcrModel* ocr_create_detector(const char* model_dir, int32_t max_side, float threshold) {
    return guarded([&] {
        if(max_side <= 0 || !(threshold >= 0 && threshold <= 1))
            throw std::invalid_argument("Expected max_side > 0 and threshold in [0, 1]");
        return new OcrModel{OcrModel::Network{std::in_place_type<OCR::DBNet>, model_directory(model_dir), max_side, threshold}};
    });
}

OcrModel* ocr_create_recognizer(const char* model_dir) {
    return guarded([&] { return new OcrModel{OcrModel::Network{std::in_place_type<OCR::CRNNNet>, model_directory(model_dir)}}; });
}

void destroy_model(OcrModel* model) {
    delete model;
}

const DetResultList* det_predict(const OcrModel* detector, const OcrImage* image) {
    return guarded([&] { return new Detections(network<OCR::DBNet>(detector).Det(image_view(image))); });
}

void free_det_results(const DetResultList* results) {
    delete static_cast<const Detections*>(results);
}

const OcrImageList* crop_rects(const RectCorners* rects, uint32_t count, const OcrImage* image) {
    return guarded([&] {
        if(count && !rects) throw std::invalid_argument("Missing text quadrilaterals");
        return new Crops(image_view(image), rects, count);
    });
}

void free_images(const OcrImageList* images) {
    delete static_cast<const Crops*>(images);
}

const TokenList* rec_predict(const OcrModel* recognizer, const OcrImage* image) {
    return guarded([&] { return new Tokens(network<OCR::CRNNNet>(recognizer).Rec(image_view(image))); });
}

void free_tokens(const TokenList* tokens) {
    delete static_cast<const Tokens*>(tokens);
}

const OcrResultList* ocr_predict(const OcrModel* detector, const OcrModel* recognizer, const OcrImage* image) {
    return guarded([&] {
        const auto& det = network<OCR::DBNet>(detector);
        const auto& rec = network<OCR::CRNNNet>(recognizer);
        const auto page = image_view(image);
        const auto boxes = det.Det(page);
        std::vector<cv::Mat> crops;
        crops.reserve(boxes.size());
        for(const auto& box : boxes) crops.push_back(crop(page, box.corners));
        return new Results(boxes, rec.Rec(crops));
    });
}

void free_ocr_results(const OcrResultList* results) {
    delete static_cast<const Results*>(results);
}

const char* ocr_last_error() {
    return last_error;
}
