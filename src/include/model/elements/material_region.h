#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Returns the number of tensor arguments of the named constitutive law.
    ///
    /// @param[in] p_law Selected isotropic constitutive law.
    /// @return Number of tensor arguments of the named constitutive law.
    size_t material_parameter_count(const std::string &p_law);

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
