#pragma once
#include "types/coordinates.h"
#include <vector>
#include <string>
namespace torchfea
{
    struct ElementBlock
    {
        std::string m_type;
        std::vector<int32_t> m_indices; // Flattened connectivity in element order.
        // Each batch has one law; its two constants may vary between elements.
        std::vector<double> m_first_parameter, m_second_parameter;
        enum class Material
        {
            neo_hookean,
            linear_elastic
        };
        Material m_material = Material::neo_hookean;
    };
} // namespace torchfea
