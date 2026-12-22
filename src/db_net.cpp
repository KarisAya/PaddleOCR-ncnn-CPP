#include "db_net.h"
#include "utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <opencv2/core.hpp>
#include <opencv2/geometry/2d.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace OCR {

DBNet::DBNet(const DetConfig& config)
    : config_(config), model_(config.model_path, config.infer_threads, config.is_fp16) {}

std::vector<OcrBox> DBNet::Det(const cv::Mat& image) const {
    // padding
    const int padding = config_.padding;
    cv::Mat pad_image = image;
    if (padding > 0)
        cv::copyMakeBorder(image, pad_image, padding, padding, padding, padding, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED,
                           cv::Scalar(255.0, 255.0, 255.0));

    // resize
    const int target_size = std::min(config_.max_side_len + 2 * padding, std::max(pad_image.rows, pad_image.cols));

    int img_rows = pad_image.rows, img_cols = pad_image.cols;
    float ratio = static_cast<float>(target_size) / std::max(img_rows, img_cols);
    int rsz_rows = std::max(static_cast<int>(img_rows * ratio) / target_stride_ * target_stride_, target_stride_);
    int rsz_cols = std::max(static_cast<int>(img_cols * ratio) / target_stride_ * target_stride_, target_stride_);
    auto out = model_.Run(pad_image, rsz_cols, rsz_rows, mean_values_, norm_values_);
    const float ratio_rows = static_cast<float>(out.h) / img_rows;
    const float ratio_cols = static_cast<float>(out.w) / img_cols;

    // binarization
    const float denorm_values[1] = {255.0f};
    out.substract_mean_normalize(0, denorm_values);

    cv::Mat pred(out.h, out.w, CV_8UC1);
    out.to_pixels(pred.data, ncnn::Mat::PIXEL_GRAY);
    cv::Mat bitmap = pred > static_cast<uint8_t>(config_.bitmap_thres * 255.0f);

    // get boxes from bitmap
    return FindBoxesFromBitmap(pred, bitmap, img_rows, img_cols, ratio_rows, ratio_cols);
}

std::vector<OcrBox> DBNet::FindBoxesFromBitmap(const cv::Mat& pred, const cv::Mat& bitmap, const int img_rows,
                                                const int img_cols, const float ratio_rows, const float ratio_cols) const {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    size_t num_contours = std::min(contours.size(), max_candidates_);

    std::vector<OcrBox> text_boxes;
    for(size_t i = 0; i < num_contours; ++i) {
        if(contours[i].size() <= 2) continue;

        cv::RotatedRect min_area_rect = cv::minAreaRect(contours[i]);

        int long_side;
        auto min_boxes = GetMinBoxes(min_area_rect, long_side);
        if(long_side < min_size_) continue;

        float box_score = BoxScoreFast(min_boxes, pred);
        if(box_score < config_.box_thres) continue;

        // unclip
        cv::RotatedRect unclip_rect = Unclip(min_boxes, config_.unclip_ratio);
        if(unclip_rect.size.height <= 1.0f || unclip_rect.size.width <= 1.0f) continue;

        min_boxes = GetMinBoxes(unclip_rect, long_side);
        if(long_side < min_size_ + 2) continue;

        OcrBox box{};
        box.score = box_score;
        for(size_t j = 0; j < 4; ++j) {
            int x = std::clamp(static_cast<int>(min_boxes[j].x / ratio_cols) - config_.padding, 0,
                               img_cols - 2 * config_.padding - 1);
            int y = std::clamp(static_cast<int>(min_boxes[j].y / ratio_rows) - config_.padding, 0,
                               img_rows - 2 * config_.padding - 1);
            box.points[j] = {x, y};
        }
        text_boxes.push_back(box);
    }
    std::reverse(text_boxes.begin(), text_boxes.end());

    return text_boxes;
}

}  // namespace OCR
