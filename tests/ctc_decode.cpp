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
    check(line.text == "图图 OCR" && line.tokens.size() == 4, "CTC collapse or trim");
    check(close(line.legacy_score, 0.5166666667), "legacy score includes trimmed spaces");
    const auto& t = line.tokens;
    check(t[0].offset == 0 && t[0].length == 3 && close(t[0].score, .2) && close(t[0].center, .2), "first run");
    check(t[1].offset == 3 && t[1].length == 3 && close(t[1].center, .45), "blank-separated repeat");
    check(t[2].offset == 6 && t[2].length == 1 && close(t[2].center, .55), "internal space");
    check(t[3].offset == 7 && t[3].length == 3 && close(t[3].center, .75), "multi-character label");

    auto edges = decode({4, 5, 5});
    check(edges.text == "片R" && edges.tokens.size() == 2, "partial whitespace trim");
    check(edges.tokens[0].length == 3 && edges.tokens[1].offset == 3 && edges.tokens[1].length == 1,
          "trimmed UTF-8 spans");
    check(close(edges.tokens[1].center, 2. / 3), "last run");
    auto single = decode({2, 2, 2});
    check(single.tokens.size() == 1 && close(single.tokens.front().center, .5), "single run");
    auto spaces = decode({1, 0, 1});
    check(spaces.text.empty() && spaces.tokens.empty() && close(spaces.legacy_score, .2), "only spaces");
    auto empty = decode({0, 0});
    check(empty.text.empty() && empty.tokens.empty() && empty.legacy_score == 0, "only blanks");
    std::cout << "CTC checks passed\n";
}
