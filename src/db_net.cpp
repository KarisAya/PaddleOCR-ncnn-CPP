#include "db_net.h"

#include <algorithm>
#include <clipper2/clipper.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace OCR {
namespace {

std::vector<cv::Point2f> GetMinBoxes(const cv::RotatedRect& rrect, int& max_side_len) {
    max_side_len = static_cast<int>(std::max(rrect.size.width, rrect.size.height));

    // get box
    cv::Point2f vertices[4];
    rrect.points(vertices);
    std::vector<cv::Point2f> box_points = std::vector<cv::Point2f>(vertices, vertices + 4);
    std::sort(box_points.begin(), box_points.end(), [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });

    int i0, i1, i2, i3;
    if(box_points[1].y > box_points[0].y) {
        i0 = 0;
        i3 = 1;
    } else {
        i0 = 1;
        i3 = 0;
    }
    if(box_points[3].y > box_points[2].y) {
        i1 = 2;
        i2 = 3;
    } else {
        i1 = 3;
        i2 = 2;
    }

    std::vector<cv::Point2f> min_box(4);
    min_box[0] = box_points[i0];
    min_box[1] = box_points[i1];
    min_box[2] = box_points[i2];
    min_box[3] = box_points[i3];
    return min_box;
}

float BoxScoreFast(const std::vector<cv::Point2f>& boxes, const cv::Mat& binary) {
    int w = binary.cols, h = binary.rows;

    float min_x = std::min({boxes[0].x, boxes[1].x, boxes[2].x, boxes[3].x});
    float max_x = std::max({boxes[0].x, boxes[1].x, boxes[2].x, boxes[3].x});
    float min_y = std::min({boxes[0].y, boxes[1].y, boxes[2].y, boxes[3].y});
    float max_y = std::max({boxes[0].y, boxes[1].y, boxes[2].y, boxes[3].y});

    min_x = std::clamp(std::floor(min_x), 0.0f, w - 1.0f);
    max_x = std::clamp(std::floor(max_x), 0.0f, w - 1.0f);
    min_y = std::clamp(std::floor(min_y), 0.0f, h - 1.0f);
    max_y = std::clamp(std::floor(max_y), 0.0f, h - 1.0f);

    cv::Mat mask = cv::Mat::zeros(static_cast<int>(max_y - min_y + 1.0f), static_cast<int>(max_x - min_x + 1.0f), CV_8UC1);

    cv::Point box[4];
    box[0] = cv::Point(static_cast<int>(boxes[0].x - min_x), static_cast<int>(boxes[0].y - min_y));
    box[1] = cv::Point(static_cast<int>(boxes[1].x - min_x), static_cast<int>(boxes[1].y - min_y));
    box[2] = cv::Point(static_cast<int>(boxes[2].x - min_x), static_cast<int>(boxes[2].y - min_y));
    box[3] = cv::Point(static_cast<int>(boxes[3].x - min_x), static_cast<int>(boxes[3].y - min_y));
    const cv::Point* pts[1] = {box};
    int npts[]{4};
    cv::fillPoly(mask, pts, npts, 1, cv::Scalar(1.0));

    cv::Mat crop_image = binary(cv::Rect(static_cast<int>(min_x), static_cast<int>(min_y), static_cast<int>(max_x - min_x + 1.0f),
                                         static_cast<int>(max_y - min_y + 1.0f)));
    return static_cast<float>(cv::mean(crop_image, mask)[0] / 255.0);
}

float GetUnclipDistance(const std::vector<cv::Point2f>& boxes) {
    constexpr float unclip_ratio = 1.4f;
    size_t num_boxes = boxes.size();
    float area = 0.0f, perimeter = 0.0f;
    for(size_t i = 0; i < num_boxes; ++i) {
        // shoelace formula
        area += boxes[i].x * boxes[(i + 1) % num_boxes].y - boxes[i].y * boxes[(i + 1) % num_boxes].x;
        perimeter += std::sqrt((boxes[i].x - boxes[(i + 1) % num_boxes].x) * (boxes[i].x - boxes[(i + 1) % num_boxes].x) +
                               (boxes[i].y - boxes[(i + 1) % num_boxes].y) * (boxes[i].y - boxes[(i + 1) % num_boxes].y));
    }
    area = std::fabs(area / 2.0f);

    if(perimeter < 1e-6) return 0.0f;
    return area * unclip_ratio / perimeter;
}

cv::RotatedRect Unclip(const std::vector<cv::Point2f>& boxes) {
    const float distance = GetUnclipDistance(boxes);

    Clipper2Lib::Paths64 paths;
    paths.emplace_back(
        Clipper2Lib::Path64{Clipper2Lib::Point64(boxes[0].x, boxes[0].y), Clipper2Lib::Point64(boxes[1].x, boxes[1].y),
                            Clipper2Lib::Point64(boxes[2].x, boxes[2].y), Clipper2Lib::Point64(boxes[3].x, boxes[3].y)});
    Clipper2Lib::Paths64 soln =
        Clipper2Lib::InflatePaths(paths, distance, Clipper2Lib::JoinType::Round, Clipper2Lib::EndType::Polygon);

    std::vector<cv::Point2f> points;
    for(const auto& sol_path : soln) {
        for(const auto& pt : sol_path) { points.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y)); }
    }

    cv::RotatedRect rrect;
    if(points.empty())
        rrect = cv::RotatedRect(cv::Point2f(0.0f, 0.0f), cv::Size2f(1.0f, 1.0f), 0.0f);
    else
        rrect = cv::minAreaRect(points);
    return rrect;
}

std::vector<DetResult> FindBoxes(const cv::Mat& pred, cv::Size image_size, float threshold) {
    constexpr float bitmap_threshold = 0.2f;
    constexpr std::size_t max_candidates = 1000;
    constexpr int min_size = 3;
    const float ratio_rows = static_cast<float>(pred.rows) / image_size.height;
    const float ratio_cols = static_cast<float>(pred.cols) / image_size.width;
    const cv::Mat bitmap = pred > static_cast<uint8_t>(bitmap_threshold * 255.0f);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
    const auto num_contours = std::min(contours.size(), max_candidates);

    std::vector<DetResult> text_boxes;
    for(size_t i = 0; i < num_contours; ++i) {
        if(contours[i].size() <= 2) continue;

        cv::RotatedRect min_area_rect = cv::minAreaRect(contours[i]);

        int long_side;
        auto min_boxes = GetMinBoxes(min_area_rect, long_side);
        if(long_side < min_size) continue;

        float box_score = BoxScoreFast(min_boxes, pred);
        if(box_score < threshold) continue;

        // unclip
        cv::RotatedRect unclip_rect = Unclip(min_boxes);
        if(unclip_rect.size.height <= 1.0f || unclip_rect.size.width <= 1.0f) continue;

        min_boxes = GetMinBoxes(unclip_rect, long_side);
        if(long_side < min_size + 2) continue;

        DetResult box{};
        box.score = box_score;
        for(size_t j = 0; j < 4; ++j) {
            const int x = std::clamp(static_cast<int>(min_boxes[j].x / ratio_cols), 0, image_size.width - 1);
            const int y = std::clamp(static_cast<int>(min_boxes[j].y / ratio_rows), 0, image_size.height - 1);
            box.corners.points[j] = {x, y};
        }
        // Clipping at image edges can collapse adjacent corners.
        if (ValidRect(box.corners, image_size)) text_boxes.push_back(box);
    }
    std::reverse(text_boxes.begin(), text_boxes.end());

    return text_boxes;
}

}  // namespace

bool ValidRect(const RectCorners& rect, cv::Size size) {
    const auto& p = rect.points;
    for (const auto& point : p) {
        if (point.x < 0 || point.x >= size.width || point.y < 0 || point.y >= size.height) return false;
    }
    // Every turn must be clockwise in image coordinates, including at the closing edge.
    for (int i = 0; i < 4; ++i) {
        const auto& a = p[i];
        const auto& b = p[(i + 1) % 4];
        const auto& c = p[(i + 2) % 4];
        const int64_t dx = b.x - a.x;
        const int64_t dy = b.y - a.y;
        if (dx * (c.y - b.y) <= dy * (c.x - b.x)) return false;
    }
    return true;
}

DBNet::DBNet(const std::filesystem::path& model_dir, int max_side, float threshold)
    : model_(model_dir, 8), max_side_(max_side), threshold_(threshold) {}

std::vector<DetResult> DBNet::Det(const cv::Mat& image) const {
    constexpr int stride = 32;
    constexpr float mean[] = {0.485f * 255.0f, 0.456f * 255.0f, 0.406f * 255.0f};
    constexpr float norm[] = {1.0f / 0.229f / 255.0f, 1.0f / 0.224f / 255.0f, 1.0f / 0.225f / 255.0f};
    constexpr float denorm[] = {255.0f};
    const int long_side = std::max(image.rows, image.cols);
    const float ratio = static_cast<float>(std::min(max_side_, long_side)) / long_side;
    const int rows = std::max(static_cast<int>(image.rows * ratio) / stride * stride, stride);
    const int cols = std::max(static_cast<int>(image.cols * ratio) / stride * stride, stride);
    auto out = model_.Run(image, cols, rows, mean, norm);
    out.substract_mean_normalize(nullptr, denorm);
    cv::Mat pred(out.h, out.w, CV_8UC1);
    out.to_pixels(pred.data, ncnn::Mat::PIXEL_GRAY);
    return FindBoxes(pred, image.size(), threshold_);
}

}  // namespace OCR
