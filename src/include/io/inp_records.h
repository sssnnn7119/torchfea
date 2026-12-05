#pragma once
#include <array>
#include <span>
#include <string_view>
#include <vector>

namespace torchfea
{
    /// Returns byte offsets for each keyword header, its data, and the next record.
    ///
    /// @param[in] p_text Text.
    /// @return Byte offsets for each keyword header, its data, and the next record.
    std::vector<std::array<size_t, 3>> inp_records(std::string_view p_text);
} // namespace torchfea
