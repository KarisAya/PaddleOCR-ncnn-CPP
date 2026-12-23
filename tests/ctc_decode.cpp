#include "ctc_decode.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static bool close(double value, double expected) {
    return std::abs(value - expected) < 1e-6;
}

int main() {
    const std::vector<std::string> keys = {"blank", " ", "图", "OCR", " \t片", "R\r"};
    auto decode = [&](std::initializer_list<int> ids) {
        std::vector<float> scores(ids.size() * keys.size());
        std::size_t i = 0;
        for (int id : ids) {
            scores[i * keys.size() + id] = (i + 1) / 10.0f;
            ++i;
        }
        return OCR::DecodeCTC(scores.data(), static_cast<int>(ids.size()), static_cast<int>(keys.size()), keys);
    };

    auto line = decode({1, 2, 2, 0, 2, 1, 3, 3, 3, 1});
    check(line.size() == 4, "CTC collapse or trim");
    check(line[0].character == "图" && close(line[0].score, .2) && close(line[0].offset, .2), "first run");
    check(line[1].character == "图" && close(line[1].offset, .45), "blank-separated repeat");
    check(line[2].character == " " && close(line[2].offset, .55), "internal space");
    check(line[3].character == "OCR" && close(line[3].offset, .75), "multi-character label");

    auto edges = decode({4, 5, 5});
    check(edges.size() == 2 && edges[0].character == "片" && edges[1].character == "R", "partial whitespace trim");
    check(close(edges[1].offset, 2. / 3), "last run");
    auto single = decode({2, 2, 2});
    check(single.size() == 1 && close(single.front().offset, .5), "single run");
    check(decode({1, 0, 1}).empty(), "only spaces");
    check(decode({0, 0}).empty(), "only blanks");
    std::cout << "CTC checks passed\n";
}
