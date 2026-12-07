#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Stores a material contribution on local rows of a single element type.
    struct MaterialRegion
    {
        std::string m_name;
        std::string m_law;
        std::vector<int32_t> m_rows;
        std::vector<Tensor> m_parameters;
        bool m_whole_block = false;
    };
} // namespace torchfea
