#include "ocr_test.h"

#include <png.h>

#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) try {
    if (argc != 2 || (std::string_view(argv[1]) != "read_page" && std::string_view(argv[1]) != "read_lines"))
        throw std::invalid_argument("Usage: ocr_test read_page|read_lines");

    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    std::unique_ptr<png_image, decltype(&png_image_free)> cleanup(&png, png_image_free);
    if (!png_image_begin_read_from_file(&png, "tests/ocr.png")) throw std::runtime_error(png.message);
    png.format = PNG_FORMAT_BGR;
    std::vector<uint8_t> pixels(PNG_IMAGE_SIZE(png));
    const png_color white{255, 255, 255};
    if (!png_image_finish_read(&png, &white, pixels.data(), 0, nullptr)) throw std::runtime_error(png.message);
    const OcrImage image{pixels.data(), static_cast<int32_t>(png.width), static_cast<int32_t>(png.height), 0};

    auto det = own(ocr_create_detector("ocr_usage/models/PP-OCRv6_medium_det", 768, 0.45f),
                   destroy_model, "ocr_create_detector");
    auto rec = own(ocr_create_recognizer("ocr_usage/models/PP-OCRv6_medium_rec"),
                   destroy_model, "ocr_create_recognizer");
    auto page = read_page(det.get(), rec.get(), &image);
    if (std::string_view(argv[1]) == "read_lines") read_lines(det.get(), rec.get(), &image, *page);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
