#include "ctc_decode.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace OCR {

TextLine DecodeCTC(const float* scores, int steps, int classes, const std::vector<std::string>& keys) {
    if (!scores || steps <= 0 || classes <= 0 || keys.size() != static_cast<std::size_t>(classes)) return {};

    constexpr char whitespace[] = " \t\n\r\f\v";
    TextLine tokens;
    int previous = 0;
    int start = 0;
    for (int t = 0; t < steps; ++t) {
        const auto row = scores + static_cast<std::size_t>(t) * classes;
        const auto best = std::max_element(row, row + classes);
        const int id = static_cast<int>(best - row);
        if (id != previous) {
            previous = id;  // A blank separates repeated labels.
            start = t;
            if (id == 0) continue;
            auto character = keys[id];
            if (tokens.empty()) character.erase(0, character.find_first_not_of(whitespace));
            if (character.empty()) continue;
            tokens.push_back({std::move(character), 0, *best});
        }
        if (id != 0 && !keys[id].empty() && !tokens.empty())
            tokens.back().offset = (static_cast<float>(start) + t + 1) / (2.0f * steps);
    }

    // Strip trailing whitespace even when it is part of a multi-character label.
    while (!tokens.empty()) {
        auto& last = tokens.back().character;
        const auto end = last.find_last_not_of(whitespace);
        if (end != std::string::npos) {
            last.resize(end + 1);
            break;
        }
        tokens.pop_back();
    }
    return tokens;
}

}  // namespace OCR
