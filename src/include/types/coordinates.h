#pragma once
#include <array>
#include <cstdint>
namespace torchfea
{
    using Point = std::array<double, 3>;
    using Face = std::array<int32_t, 3>;
} // namespace torchfea
