#include "ocr.h"
#include "crnn_net.h"
#include "db_net.h"

#include <json/json.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

struct Engine {
    bool detection;
    OCR::DBNet det;
    OCR::CRNNNet rec;
    std::string json_result;
    std::vector<OCR::TextLine> storage;
    std::vector<OcrLine> lines;
    OcrResult result{};
};

Engine* create_engine(const char* path, int detect, int side, float threshold) try {
    if (!path) return nullptr;
    auto e = std::make_unique<Engine>();
    e->detection = detect != 0;
    std::string dir(path);
    if (detect) {
        OCR::DetConfig c;
        c.model_path = dir + "/model";
        c.infer_threads = 8;
        c.padding = 0;
        c.max_side_len = side;
        c.box_thres = threshold;
        c.bitmap_thres = 0.2f;
        c.unclip_ratio = 1.4f;
        if (!e->det.Initialize(c)) return nullptr;
    } else {
        OCR::RecConfig c;
        c.model_path = dir + "/model";
        c.keys_path = dir + "/ppocr_keys.txt";
        c.reco_threads = 8;
        if (!e->rec.Initialize(c)) return nullptr;
    }
    return e.release();
} catch (...) { return nullptr; }

void destroy_engine(Engine* e) {
    delete e;
}

static std::vector<cv::Mat> images_from_bgr(int count, unsigned char** pixels, const int* sizes) {
    if (count < 0 || (count && (!pixels || !sizes))) throw std::invalid_argument("Invalid batch");
    std::vector<cv::Mat> images;
    images.reserve(count);
    for (int i = 0; i < count; ++i, sizes += 2) {
        if (!pixels[i] || sizes[0] <= 0 || sizes[1] <= 0) throw std::invalid_argument("Invalid image");
        images.emplace_back(sizes[0], sizes[1], CV_8UC3, pixels[i]);
    }
    return images;
}

const OcrResult* predict_rec(Engine* e, int count, unsigned char** pixels, int* sizes) try {
    if (!e || e->detection) return nullptr;
    e->storage = e->rec.Rec(images_from_bgr(count, pixels, sizes));
    // Take pointers only after all strings and token vectors have reached their final locations.
    e->lines.clear();
    e->lines.reserve(e->storage.size());
    for (const auto& line : e->storage) {
        const auto& tokens = line.tokens;
        e->lines.push_back({line.text.c_str(), static_cast<float>(line.legacy_score),
                            static_cast<uint32_t>(tokens.size()),
                            tokens.empty() ? nullptr : tokens.data()});
    }
    e->result = {static_cast<uint32_t>(count), count ? e->lines.data() : nullptr};
    return &e->result;
} catch (...) { return nullptr; }

const char* predict(Engine* e, int detect, int count, unsigned char** pixels, int* sizes) try {
    if (!e || e->detection != (detect != 0)) return nullptr;
    const auto images = images_from_bgr(count, pixels, sizes);
    json rows = json::array();
    if (detect) {
        for (const auto& b : e->det.Det(images.at(0))) {
            json points = json::array();
            for (auto p : b.points) points.push_back({p.x, p.y});
            rows.push_back({{"points", points}, {"score", b.score}});
        }
    } else {
        for (const auto& line : e->rec.Rec(images))
            rows.push_back({line.text, line.legacy_score});
    }
    e->json_result = rows.dump();
    return e->json_result.c_str();
} catch (...) { return nullptr; }
