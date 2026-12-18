#include <json/json.hpp>
#include <numeric>

#include "crnn_net.h"
#include "db_net.h"

using json = nlohmann::json;
struct Engine {
    OCR::DBNet det;
    OCR::CRNNNet rec;
    std::string result;
};
#define API extern "C" __declspec(dllexport)
API Engine* create_engine(const char* path, int detect, int side, float threshold) try {
    auto e = std::make_unique<Engine>();
    std::string dir(path);
    if(detect) {
        OCR::DetConfig c;
        c.model_path = dir + "/PP_OCRv6_medium_det";
        c.infer_threads = 8;
        c.padding = 0;
        c.max_side_len = side;
        c.box_thres = threshold;
        c.bitmap_thres = 0.2f;
        c.unclip_ratio = 1.4f;
        if(!e->det.Initialize(c)) return nullptr;
    } else {
        OCR::RecConfig c;
        c.model_path = dir + "/PP_OCRv6_medium_rec";
        c.keys_path = dir + "/ppocr_keys_v6.txt";
        c.reco_threads = 8;
        if(!e->rec.Initialize(c)) return nullptr;
    }
    return e.release();
} catch(...) { return nullptr; }
API void destroy_engine(Engine* e) {
    delete e;
}
API const char* predict(Engine* e, int detect, int count, unsigned char** pixels, int* sizes) try {
    std::vector<cv::Mat> images;
    for(int i = 0; i < count; i++) images.emplace_back(sizes[2 * i], sizes[2 * i + 1], CV_8UC3, pixels[i]);
    json rows = json::array();
    if(detect) {
        for(auto& b : e->det.Det(images.at(0))) {
            json points = json::array();
            for(auto p : b.points) points.push_back({p.x, p.y});
            rows.push_back({{"points", points}, {"score", b.score}});
        }
    } else {
        for(auto& r : e->rec.Rec(images)) {
            double score = r.scores.empty() ? 0 : std::accumulate(r.scores.begin(), r.scores.end(), 0.0) / r.scores.size();
            rows.push_back({r.text, score});
        }
    }
    e->result = rows.dump();
    return e->result.c_str();
} catch(...) { return nullptr; }
