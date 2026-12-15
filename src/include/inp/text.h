#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace torchfea::inp::text
{
    /// Removes surrounding ASCII whitespace from a text field.
    ///
    /// @param[in] p_text Input field.
    /// @return Field with surrounding ASCII whitespace removed.
    std::string trim(std::string_view p_text);

    /// Converts ASCII letters to uppercase without changing the process locale.
    ///
    /// @param[in] p_text Input keyword.
    /// @return Keyword with ASCII letters in uppercase.
    std::string upper(std::string p_text);

    /// Converts ASCII letters to lowercase without changing the process locale.
    ///
    /// @param[in] p_text Input keyword parameter.
    /// @return Parameter with ASCII letters in lowercase.
    std::string lower(std::string p_text);

    /// Joins ordered text fields using the supplied separator.
    ///
    /// @param[in] p_parts Ordered text fields.
    /// @param[in] p_separator Text inserted between consecutive fields.
    /// @return Joined line.
    std::string join(const std::vector<std::string> &p_parts, std::string_view p_separator);

    /// Recognizes an unsigned Abaqus label in a node or element reference.
    /// @param[in] p_text Candidate label or selection name.
    /// @return True for nonempty unsigned decimal text.
    bool is_label(std::string_view p_text);

    /// Parses one decimal integer field completely, including an optional sign.
    ///
    /// @param[in] p_text Input field.
    /// @return Parsed integer.
    int64_t integer(const std::string &p_text);

    /// Reads an option from parsed Abaqus header fields.
    /// @param[in] p_options Header fields after the keyword.
    /// @param[in] p_name Lowercase option name.
    /// @return Unquoted value, an empty string for a flag, or no value when absent.
    std::optional<std::string> find_option(std::span<const std::string> p_options, const std::string &p_name);

    /// Splits a header or data line at commas outside quoted fields.
    ///
    /// @param[in] p_text Input line.
    /// @return Trimmed fields, preserving empty entries.
    std::vector<std::string> _fields(std::string_view p_text);
} // namespace torchfea::inp::text
