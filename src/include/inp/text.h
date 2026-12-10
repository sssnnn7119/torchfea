#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace torchfea::inp::text
{
    /// @param[in] p_text Input field.
    /// @return Field with surrounding ASCII whitespace removed.
    std::string trim(std::string_view p_text);

    /// @param[in] p_text Input keyword.
    /// @return Keyword with ASCII letters in uppercase.
    std::string upper(std::string p_text);

    /// @param[in] p_text Input keyword parameter.
    /// @return Parameter with ASCII letters in lowercase.
    std::string lower(std::string p_text);

    /// @param[in] p_parts Ordered text fields.
    /// @param[in] p_separator Text inserted between consecutive fields.
    /// @return Joined line.
    std::string join(const std::vector<std::string> &p_parts, std::string_view p_separator);
    /// Parses one decimal integer field completely, including an optional sign.
    ///
    /// @param[in] p_text Input field.
    /// @return Parsed integer.
    int64_t integer(const std::string &p_text);

    /// Splits a header or data line at commas outside quoted fields.
    ///
    /// @param[in] p_text Input line.
    /// @return Trimmed fields, preserving empty entries.
    std::vector<std::string> _fields(std::string_view p_text);
} // namespace torchfea::inp::text
