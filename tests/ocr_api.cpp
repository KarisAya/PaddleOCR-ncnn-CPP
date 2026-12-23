#include "ocr.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using ModelPtr = std::unique_ptr<OcrModel, decltype(&destroy_model)>;

template <typename T>
static auto own(const T* list, void (*release)(const T*)) {
    return std::unique_ptr<const T, decltype(release)>(list, release);
}

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(std::string(message) + " (" + ocr_last_error() + ")");
}

// A one-channel Crop network lets pixels describe either a DB mask or CTC scores.
// The models are generated locally, so the ABI test needs no downloaded weights.
class Fixture {
public:
    fs::path dir = fs::path(u8"OCR 中文 한글 𠮷😀 ") += std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    std::string path;

    Fixture() {
        const auto bytes = dir.u8string();
        path.assign(bytes.begin(), bytes.end());
        check(fs::create_directory(dir), "create UTF-8 directory");
    }
    ~Fixture() {
        std::error_code ec;
        for (const auto* file : {"model.param", "model.bin", "ppocr_keys.txt"}) fs::remove(dir / file, ec);
        fs::remove(dir, ec);
    }
    void write(const char* name, const char* content) const {
        std::ofstream file(dir / name, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << content;
    }
};

int main() try {
    Fixture fixture;
    const char* path = fixture.path.c_str();
    destroy_model(nullptr);
    check(!ocr_create_recognizer(nullptr) && *ocr_last_error(), "null path");
    check(!ocr_create_detector("", 32, 0.5f), "empty path");
    check(!ocr_create_detector(path, 0, 0.5f), "invalid max_side");
    check(!ocr_create_detector(path, 96, std::numeric_limits<float>::quiet_NaN()), "invalid threshold");
    check(!ocr_predict(nullptr, nullptr, nullptr) && *ocr_last_error(), "null handle");
    fixture.write("model.param", "7767517\n2 2\nInput in 0 1 x\nCrop crop 1 1 x y 0=0 1=0 2=0 3=-233 4=-233 5=1\n");
    fixture.write("model.bin", "");
    ModelPtr det(ocr_create_detector(path, 96, 0.45f), destroy_model);
    check(det && !*ocr_last_error(), "load detector without dictionary");
    check(!ocr_create_recognizer(path) && std::strstr(ocr_last_error(), "ppocr_keys.txt"), "missing dictionary");
    fixture.write("ppocr_keys.txt", "blank\r\n图\r\nOCR\r\n");
    ModelPtr rec(ocr_create_recognizer(path), destroy_model);
    check(rec && !*ocr_last_error(), "load recognizer");

    constexpr int stride = 96 * 3 + 13;
    std::vector<uint8_t> mask(64 * stride), blank(mask.size());
    for (int y = 20; y < 40; ++y)
        for (int x = 12; x < 44; ++x) mask[y * stride + x * 3] = 255;
    const OcrImage page{mask.data(), 96, 64, stride};
    const OcrImage empty{blank.data(), 96, 64, 0};
    check(!det_predict(rec.get(), &page) && !rec_predict(det.get(), &page), "wrong model type");
    auto boxes = own(det_predict(det.get(), &page), free_det_results);
    check(boxes && boxes->count == 1, "detect one region");
    const auto& box = boxes->items[0];
    check(box.corners.points[0].x < 12 && box.corners.points[2].x > 43 && box.score > .99f, "padded image");
    auto none = own(det_predict(det.get(), &empty), free_det_results);
    check(none && !none->count && !none->items, "empty detections");
    auto no_lines = own(ocr_predict(det.get(), rec.get(), &empty), free_ocr_results);
    check(no_lines && !no_lines->count && !no_lines->items, "empty page");
    auto no_images = own(crop_rects(nullptr, 0, &page), free_images);
    check(no_images && !no_images->count && !no_images->items, "empty crops");
    const RectCorners invalid{};
    check(!crop_rects(nullptr, 1, &page) && !crop_rects(&invalid, 1, &page), "invalid corners");

    const RectCorners rects[] = {box.corners, {{{12, 20}, {43, 20}, {43, 39}, {12, 39}}}};
    auto crops = own(crop_rects(rects, 2, &page), free_images);
    check(crops && crops->count == 2, "one crop per rectangle");
    const auto& solid = crops->items[1];
    check(solid.width == 32 && solid.height == 20 && solid.data[0] == 255, "crop order and dimensions");

    std::vector<uint8_t> pixels(48 * 16);
    for (int y = 0; y < 36; ++y) pixels[y * 16 + (y < 12 ? 3 : 6)] = 255;
    const OcrImage text{pixels.data(), 3, 48, 16};
    const OcrImage white{blank.data(), 3, 48, 0};
    auto tokens = own(rec_predict(rec.get(), &text), free_tokens);
    check(tokens && tokens->count == 2, "recognize one cropped line");
    const auto* t = tokens->items;
    check(std::strcmp(t[0].character, "图") == 0 && std::strcmp(t[1].character, "OCR") == 0, "UTF-8 labels");
    check(std::abs(t[0].offset - .125f) < 1e-5f && std::abs(t[1].offset - .5f) < 1e-5f, "CTC offsets");
    auto spaces = own(rec_predict(rec.get(), &white), free_tokens);
    check(spaces && !spaces->count && !spaces->items, "blank line");
    for (auto bad : {OcrImage{nullptr, 3, 48, 0}, OcrImage{pixels.data(), 0, 48, 0},
                     OcrImage{pixels.data(), 3, 48, 8}, OcrImage{pixels.data(), 3, 48, -1}})
        check(!rec_predict(rec.get(), &bad) && *ocr_last_error(), "invalid image");

    // This fixture's class count is the resized crop width. Give it a matching dictionary.
    const auto& crop = crops->items[0];
    check(!ocr_predict(det.get(), rec.get(), &page) && std::strstr(ocr_last_error(), "class count"), "worker error");
    const int classes = static_cast<int>(crop.width * (48.f / crop.height));
    std::string keys = "blank\n";
    for (int i = 1; i < classes; ++i) keys += "X\n";
    fixture.write("ppocr_keys.txt", keys.c_str());
    rec.reset(ocr_create_recognizer(path));
    auto line = own(rec_predict(rec.get(), &crop), free_tokens);
    auto results = own(ocr_predict(det.get(), rec.get(), &page), free_ocr_results);
    check(line && line->count && results && results->count == 1, "both recognition paths");
    det.reset();
    rec.reset();
    mask.clear();
    check(solid.data[0] == 255 && std::strcmp(t[0].character, "图") == 0, "independent crop and token storage");
    const auto& result = results->items[0];
    check(result.score == box.score && result.tokens.count == line->count, "preserve detection and recognition");
    for (int i = 0; i < 4; ++i) {
        const auto& a = result.corners.points[i];
        const auto& b = box.corners.points[i];
        check(a.x == b.x && a.y == b.y, "preserve corners");
    }
    for (uint32_t i = 0; i < line->count; ++i) {
        const auto& a = result.tokens.items[i];
        const auto& b = line->items[i];
        check(std::strcmp(a.character, b.character) == 0 && a.offset == b.offset && a.score == b.score, "same tokens");
    }
    std::cout << "OCR API checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
