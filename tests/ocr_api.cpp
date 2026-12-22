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
using EnginePtr = std::unique_ptr<OcrEngine, decltype(&ocr_destroy)>;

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
    ocr_destroy(nullptr);
    check(!ocr_create_recognizer(nullptr) && *ocr_last_error(), "null path");
    check(!ocr_create_detector("", 32, 0.5f), "empty path");
    check(!ocr_create_detector(path, 0, 0.5f), "invalid max_side");
    check(!ocr_create_detector(path, 96, std::numeric_limits<float>::quiet_NaN()), "invalid threshold");
    check(!ocr_predict(nullptr, nullptr, 0) && *ocr_last_error(), "null handle");
    fixture.write("model.param", "7767517\n2 2\nInput in 0 1 x\nCrop crop 1 1 x y 0=0 1=0 2=0 3=-233 4=-233 5=1\n");
    fixture.write("model.bin", "");
    EnginePtr det(ocr_create_detector(path, 96, 0.45f), ocr_destroy);
    check(det && !*ocr_last_error(), "load detector without dictionary");
    check(!ocr_create_recognizer(path) && std::strstr(ocr_last_error(), "ppocr_keys.txt"), "missing dictionary");
    fixture.write("ppocr_keys.txt", "blank\r\n图\r\nOCR\r\n");
    EnginePtr rec(ocr_create_recognizer(path), ocr_destroy);
    check(rec && !*ocr_last_error(), "load recognizer");

    const auto* empty = ocr_predict(det.get(), nullptr, 0);
    check(empty && empty->kind == OCR_DETECTION && !empty->count && !empty->detections, "empty detection batch");
    empty = ocr_predict(rec.get(), nullptr, 0);
    check(empty && empty->kind == OCR_RECOGNITION && !empty->count && !empty->lines, "empty recognition batch");
    check(!ocr_predict(det.get(), nullptr, -1) && !ocr_predict(rec.get(), nullptr, 1), "invalid batch");

    constexpr int stride = 96 * 3 + 13;
    std::vector<uint8_t> mask(64 * stride), blank(mask.size());
    for (int y = 20; y < 40; ++y)
        for (int x = 12; x < 44; ++x) mask[y * stride + x * 3] = 255;
    OcrImage pages[] = {{blank.data(), 96, 64, 0}, {mask.data(), 96, 64, stride}};
    auto* boxes = ocr_predict(det.get(), pages, 2);
    check(boxes && boxes->kind == OCR_DETECTION && boxes->count == 2, "detection header");
    const auto* groups = boxes->detections;
    check(!groups[0].box_count && !groups[0].boxes && groups[1].box_count == 1, "group detections by image");
    const auto& box = groups[1].boxes[0];
    check(box.points[0].x < 12 && box.points[2].x > 43 && box.score > .99f, "padded detection image");

    std::vector<uint8_t> pixels(48 * 16);
    for (int y = 0; y < 36; ++y) pixels[y * 16 + (y < 12 ? 3 : 6)] = 255;
    OcrImage crops[] = {{pixels.data(), 3, 48, 16}, {blank.data(), 3, 48, 0}};
    const auto* result = ocr_predict(rec.get(), crops, 2);
    check(result && result->kind == OCR_RECOGNITION && result->count == 2, "recognition header");
    const auto& line = result->lines[0];
    check(std::strcmp(line.text, "图OCR") == 0 && line.token_count == 2 && line.score > .99f, "CTC text");
    check(line.tokens[0].length == 3 && line.tokens[1].offset == 3 && line.tokens[1].length == 3, "UTF-8 offsets");
    check(std::abs(line.tokens[0].center - .125f) < 1e-5f && std::abs(line.tokens[1].center - .5f) < 1e-5f, "CTC centers");
    const auto& white = result->lines[1];
    check(!*white.text && !white.token_count && !white.tokens && !white.score, "blank line");
    check(groups[1].boxes[0].score > .99f, "other engine keeps its own results");

    for (auto invalid : {OcrImage{nullptr, 3, 48, 0}, OcrImage{pixels.data(), 0, 48, 0},
                         OcrImage{pixels.data(), 3, 48, 8}, OcrImage{pixels.data(), 3, 48, -1}})
        check(!ocr_predict(rec.get(), &invalid, 1) && *ocr_last_error(), "invalid image");
    crops[1].width = 4;
    check(!ocr_predict(rec.get(), crops, 2) && std::strstr(ocr_last_error(), "class count"), "worker error");
    result = ocr_predict(rec.get(), crops, 1);
    check(result && result->count == 1 && !*ocr_last_error(), "successful reuse after failure");
    std::cout << "OCR API checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
