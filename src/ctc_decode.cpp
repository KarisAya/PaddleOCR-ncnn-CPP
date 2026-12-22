#include "ctc_decode.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace OCR
{

// Trim the same ASCII whitespace as the original decoder, including whitespace
// that is part of a multi-character dictionary entry.
static void TrimTokens(TextLine& line)
{
    constexpr char whitespace[] = " \t\n\r\f\v";
    const auto begin = line.text.find_first_not_of(whitespace);
    if (begin == std::string::npos)
    {
        line.text.clear();
        line.tokens.clear();
        return;
    }
    const auto end = line.text.find_last_not_of(whitespace) + 1;
    if (begin == 0 && end == line.text.size()) return;

    auto dst = line.tokens.begin();
    for (auto token : line.tokens)
    {
        const auto left = std::max<std::size_t>(begin, token.offset);
        const auto right = std::min<std::size_t>(end, token.offset + token.length);
        if (right <= left) continue;
        token.offset = static_cast<uint32_t>(left - begin);
        token.length = static_cast<uint32_t>(right - left);
        *dst++ = token;
    }
    line.tokens.erase(dst, line.tokens.end());
    line.text.erase(end);
    line.text.erase(0, begin);
}

TextLine DecodeCTC(const float* scores, int steps, int classes, const std::vector<std::string>& keys)
{
    if (!scores || steps <= 0 || classes <= 0 || keys.size() != static_cast<std::size_t>(classes))
        return {};

    TextLine line;
    int previous = 0;
    int start = 0;
    int emitted = 0;
    double sum = 0;
    for (int t = 0; t < steps; ++t)
    {
        const auto row = scores + static_cast<std::size_t>(t) * classes;
        const auto best = std::max_element(row, row + classes);
        const int id = static_cast<int>(best - row);
        if (id != previous)
        {
            previous = id;  // A blank separates repeated labels, e.g. A, blank, A.
            if (id == 0) continue;
            sum += *best;
            ++emitted;
            const auto& key = keys[id];
            if (key.empty()) continue;
            if (key.size() > std::numeric_limits<uint32_t>::max() - line.text.size()) return {};
            start = t;
            line.tokens.push_back({static_cast<uint32_t>(line.text.size()),
                                   static_cast<uint32_t>(key.size()), 0, *best});
            line.text += key;
        }
        // The current non-blank run occupies [start, t + 1) in the original crop.
        if (id != 0 && !keys[id].empty())
            line.tokens.back().center = (static_cast<float>(start) + t + 1) / (2.0f * steps);
    }
    line.score = emitted ? static_cast<float>(sum / emitted) : 0;
    TrimTokens(line);
    return line;
}

}  // namespace OCR
