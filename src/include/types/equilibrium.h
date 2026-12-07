#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    /// Stores the local quadrature results of a batch of cells or faces.
    struct NodalEvaluation
    {
        Tensor m_energy;   ///< Scalar potential per cell or face.
        Tensor m_residual; ///< Local residual in [cell, row] order.
        Tensor m_tangent;  ///< Local derivative in [cell, row, column] order.
    };

    /// Stores unassembled residual entries and their redundant DOF indices.
    struct IndexedResidual
    {
        Tensor m_indices; ///< One-dimensional RGC row indices. Repeated indices accumulate.
        Tensor m_values;  ///< Signed residual values in index order.
    };

    /// Stores the derivative of a residual with respect to redundant coordinates in COO form.
    struct CoordinateTangent
    {
        Tensor m_rows;    ///< RGC indices of the residual equations.
        Tensor m_columns; ///< RGC indices of the differentiated coordinates.
        Tensor m_values;  ///< Directional entries in row and column index order.
    };

    /// Stores the residual and optional tangent of an object in the full RGC layout.
    struct EquilibriumContribution
    {
        IndexedResidual m_residual;
        CoordinateTangent m_tangent;
    };
} // namespace torchfea
