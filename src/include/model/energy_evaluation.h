#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Stores local potential energy and nodal derivatives before assembly.
    /// Leaves unrequested derivative tensors undefined.
    struct EnergyEvaluation
    {
        Tensor m_energy;   ///< Potential energy per cell or face.
        Tensor m_residual; ///< Residual in local node-major order for each cell or face.
        Tensor m_tangent;  ///< Hessian in the same local order for each cell or face.
    };
} // namespace torchfea
