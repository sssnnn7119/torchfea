#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace torchfea::inp
{
    class InpRecord;

    /// Splits a header or data line at commas outside quoted fields.
    ///
    /// @param[in] p_text Input line.
    /// @return Trimmed fields, preserving empty entries.
    std::vector<std::string> _fields(std::string_view p_text);
    /// Parses one keyword and binds its original source bytes.
    ///
    /// @param[in] p_header Keyword line and any continuations.
    /// @param[in] p_data Data and comment lines with line terminators.
    /// @return Typed record or an opaque record for unsupported input.
    std::shared_ptr<InpRecord> _parse_record(const std::string &p_header,
                                             const std::vector<std::string> &p_data);

    namespace detail
    {
        /// @param[in] p_text Input field.
        /// @return Field with surrounding ASCII whitespace removed.
        inline std::string trim(const std::string_view p_text)
        {
            const auto first = p_text.find_first_not_of(" \t\r\n\v\f");
            return first == p_text.npos ? ""
                                        : std::string(p_text.substr(
                                              first, p_text.find_last_not_of(" \t\r\n\v\f") - first + 1));
        }

        /// @param[in] p_text Input keyword.
        /// @return Keyword with ASCII letters in uppercase.
        inline std::string upper(std::string p_text)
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

        /// @param[in] p_text Input keyword parameter.
        /// @return Parameter with ASCII letters in lowercase.
        inline std::string lower(std::string p_text)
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

        /// @param[in] p_parts Ordered text fields.
        /// @param[in] p_separator Text inserted between consecutive fields.
        /// @return Joined line.
        inline std::string join(const std::vector<std::string> &p_parts, const std::string_view p_separator)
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
        /// Parses one decimal integer field completely, including an optional sign.
        ///
        /// @param[in] p_text Input field.
        /// @return Parsed integer.
        int64_t integer(const std::string &p_text);
    } // namespace detail
} // namespace torchfea::inp
