#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    struct MaterialResponse
    {
        Tensor m_energy_density;
        Tensor m_stress;     // dW/dF [cell, reference axis, spatial axis]
        Tensor m_elasticity; // d²W/dF² [cell, ref, spatial, ref, spatial]
    };
} // namespace torchfea
