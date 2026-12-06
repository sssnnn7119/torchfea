#pragma once
#include <nlohmann/json_fwd.hpp>
#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace torchfea
{
    /// Decodes one source record to keyword, record type and positional fields.
    /// @param[in] p_header Physical header lines.
    /// @param[in] p_body Data and comment lines up to the following keyword.
    /// @return Keyword, type and typed field values.
    nlohmann::json inp_keyword(std::string_view p_header, std::string_view p_body);
    /// Classifies one physical line for incremental document editing.
    /// @param[in] p_text Line bytes.
    /// @return JSON pair containing keyword, comment or data and the normalized keyword name.
    std::string classify_inp_line(std::string_view p_text);
    /// Parses typed INP records and retains byte offsets for verbatim source replay.
    /// @param[in] p_text INP source bytes.
    /// @return JSON array of (start, data start, end, keyword, record type and arguments).
    std::string parse_inp_document(std::string_view p_text);
    /// Formats an editable record, preserving unknown options, comments and untouched source.
    /// @param[in] p_document JSON record fields, original source and known header options.
    /// @param[in] p_mode Select header fields, data lines, rendered text or source-preserving output.
    /// @return JSON representation of the requested output.
    std::string format_inp_record(std::string_view p_document, int p_mode);
    /// Writes a zero-based editable part as an Abaqus mesh with one-based labels.
    /// @param[in] p_fields JSON part name, coordinates, element blocks, node and element sets, and surfaces.
    /// @return JSON string containing the generated INP source.
    std::string export_inp_part(std::string_view p_fields);

    /// Returns byte offsets for each keyword header, its data, and the next record.
    ///
    /// @param[in] p_text Original Abaqus input bytes.
    /// @return Byte offsets for each keyword header, its data, and the next record.
    std::vector<std::array<size_t, 3>> inp_records(std::string_view p_text);
}
