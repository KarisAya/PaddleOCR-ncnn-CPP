#include "crnn_net.h"

#include "plog/Log.h"
#include "plog/Record.h"

#include <opencv2/core/mat.hpp>

#include <mat.h>
#include <option.h>

#include <algorithm>
#include <fstream>
#include <utility>

namespace OCR
{

CRNNNet::CRNNNet(const RecConfig &config)
{
    Initialize(config);
}

CRNNNet::CRNNNet(CRNNNet &&other) noexcept
    : config_(std::exchange(other.config_, {}))
    , net_(std::move(other.net_))
    , keys_(std::move(other.keys_))
{

}

CRNNNet & CRNNNet::operator = (CRNNNet &&other) noexcept
{
    if (this != &other)
    {
        config_ = std::exchange(other.config_, {});
        net_ = std::move(other.net_);
        keys_ = std::move(other.keys_);
    }
    return *this;
}

bool CRNNNet::Initialize(const RecConfig &config)
{
    config_ = config;

    // create net
    net_ = std::make_unique<ncnn::Net>();
    net_->opt.num_threads = config_.infer_threads;
    net_->opt.use_fp16_packed = config_.is_fp16;
    net_->opt.use_fp16_storage = config_.is_fp16;
    net_->opt.use_fp16_arithmetic = config_.is_fp16;

    // load keys
    std::string line;
    std::ifstream ifs{config_.keys_path};
    if (!ifs.is_open())
    {
        PLOGE << "Failed to load keys " << config_.keys_path;
        return false;
    }
    keys_.clear();
    while (std::getline(ifs, line))
        keys_.emplace_back(line);
    PLOGD << "Total keys: " << keys_.size();

    if (net_->load_param((config_.model_path + ".param").c_str()) ||
        net_->load_model((config_.model_path + ".bin").c_str()))
    {
        PLOGE << "Failed to load model " << config_.model_path;
        net_.reset();
        return false;
    }

    return true;
}

std::vector<TextLine> CRNNNet::Rec(const std::vector<cv::Mat> &text_images) const
{
    std::vector<TextLine> text_lines(text_images.size());

    int num_lines = static_cast<int>(text_images.size());
    #pragma omp parallel for num_threads(config_.reco_threads) schedule(dynamic)
    for (int i = 0; i < num_lines; ++i)
    {
        text_lines[i] = Rec(text_images[i]);
    }

    return text_lines;
}

TextLine CRNNNet::Rec(const cv::Mat &text_image) const
{
    // resize
    float ratio = static_cast<float>(target_h_) / text_image.rows;
    int rsz_w = std::max(1, static_cast<int>(text_image.cols * ratio));

    ncnn::Mat blob = ncnn::Mat::from_pixels_resize(text_image.data, ncnn::Mat::PIXEL_BGR,
        text_image.cols, text_image.rows, rsz_w, target_h_);
    blob.substract_mean_normalize(mean_values_, norm_values_);

    // inference
    ncnn::Extractor ex = net_->create_extractor();
    ncnn::Mat out;
    if (ex.input("input", blob) != 0 || ex.extract("output", out) != 0 || out.empty())
        return {};
    if (out.w != static_cast<int>(keys_.size()))
    {
        PLOGE << "Unmatched scores: " << out.w << " != " << keys_.size();
        return {};
    }
    return DecodeCTC(static_cast<const float*>(out.data), out.h, out.w, keys_);
}

}   // namespace OCR
