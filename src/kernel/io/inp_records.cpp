#include "io/inp_records.h"
#include <cctype>

namespace torchfea
{
    std::vector<std::array<size_t, 3>> inp_records(std::string_view p_text)
    {
        std::vector<std::array<size_t, 3>> records;
        size_t begin = p_text.starts_with("\xEF\xBB\xBF") ? 3 : 0;
        bool continuation = false;
        while (begin < p_text.size())
        {
            size_t end = p_text.find_first_of("\r\n", begin);
            if (end == std::string_view::npos)
                end = p_text.size();
            const auto line = p_text.substr(begin, end - begin);
            if (end < p_text.size() && p_text[end] == '\r')
                ++end;
            if (end < p_text.size() && p_text[end] == '\n')
                ++end;
            const auto first = line.find_first_not_of(" \t\f\v");
            const auto content = first == std::string_view::npos ? std::string_view() : line.substr(first);
            const bool keyword = content.starts_with("*") && !content.starts_with("**");
            if (keyword ||
                (continuation && !content.empty() && std::isalpha(static_cast<unsigned char>(content[0]))))
            {
                if (keyword)
                {
                    if (!records.empty())
                        records.back()[2] = begin;
                    records.push_back({begin, end, p_text.size()});
                }
                else
                    records.back()[1] = end;
                continuation = content[content.find_last_not_of(" \t\f\v")] == ',';
            }
            else
                continuation = false;
            begin = end;
        }
        return records;
    }
} // namespace torchfea
