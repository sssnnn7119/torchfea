#include "inp/text.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>

namespace torchfea::inp::text
{
    std::string trim(const std::string_view p_text)
    {
        const auto first = p_text.find_first_not_of(" \t\r\n\v\f");
        return first == p_text.npos
                   ? ""
                   : std::string(p_text.substr(first, p_text.find_last_not_of(" \t\r\n\v\f") - first + 1));
    }

    std::string upper(std::string p_text)
    {
        for (char &letter : p_text)
        {
            if (letter >= 'a' && letter <= 'z')
            {
                letter = static_cast<char>(letter - 'a' + 'A');
            }
        }
        return p_text;
    }

    std::string lower(std::string p_text)
    {
        for (char &letter : p_text)
        {
            if (letter >= 'A' && letter <= 'Z')
            {
                letter = static_cast<char>(letter - 'A' + 'a');
            }
        }
        return p_text;
    }

    std::string join(const std::vector<std::string> &p_parts, const std::string_view p_separator)
    {
        std::string result;
        for (size_t i = 0; i < p_parts.size(); ++i)
        {
            if (i)
            {
                result += p_separator;
            }
            result += p_parts[i];
        }
        return result;
    }

    bool is_label(const std::string_view p_text)
    {
        return !p_text.empty() && p_text.find_first_not_of("0123456789") == p_text.npos;
    }

    int64_t integer(const std::string &p_text)
    {
        int64_t value;
        const char *start = p_text.data();
        const char *const end = start + p_text.size();
        if (start != end && *start == '+')
        {
            ++start;
            if (start == end || *start < '0' || *start > '9')
            {
                throw std::invalid_argument("Invalid integer field: " + p_text);
            }
        }
        const auto result = std::from_chars(start, end, value);
        if (result.ec != std::errc{} || result.ptr != end)
        {
            throw std::invalid_argument("Invalid integer field: " + p_text);
        }
        return value;
    }

    std::optional<std::string> find_option(const std::span<const std::string> p_options, const std::string &p_name)
    {
        for (const auto &token : p_options)
        {
            const auto separator = token.find('=');
            if (lower(trim(token.substr(0, separator))) != p_name)
            {
                continue;
            }
            if (separator == token.npos)
            {
                return "";
            }
            const auto value = trim(token.substr(separator + 1));
            const auto first = value.find_first_not_of('"');
            return first == value.npos ? "" : value.substr(first, value.find_last_not_of('"') - first + 1);
        }
        return std::nullopt;
    }

    std::vector<std::string> _fields(const std::string_view p_text)
    {
        std::vector<std::string> result;
        size_t start = 0;
        // The Python lookahead counts quotation marks to the right of each comma.
        bool quoted = std::count(p_text.begin(), p_text.end(), '"') % 2;
        for (size_t i = 0; i < p_text.size(); ++i)
        {
            if (p_text[i] == '"')
            {
                quoted = !quoted;
            }
            else if (p_text[i] == ',' && !quoted)
            {
                result.push_back(trim(p_text.substr(start, i - start)));
                start = i + 1;
            }
        }
        result.push_back(trim(p_text.substr(start)));
        return result;
    }
} // namespace torchfea::inp::text
