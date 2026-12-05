#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    struct CellResponse
    {
        Tensor m_energy;   // [cell]
        Tensor m_residual; // [cell, row_dof]
        Tensor m_tangent;  // [cell, row_dof, column_dof]
    };
} // namespace torchfea
