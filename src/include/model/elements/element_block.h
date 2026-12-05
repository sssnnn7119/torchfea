#pragma once
#include "types/coordinates.h"
#include <vector>
#include <string>
namespace torchfea
{
    struct ElementBlock
    {
        std::string m_type;
        std::vector<std::array<int32_t, 4>> m_tetrahedra;
        std::vector<double> m_mu, m_kappa;
    };
} // namespace torchfea
