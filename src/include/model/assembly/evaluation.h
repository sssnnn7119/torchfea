#pragma once
#include "types/sparse.h"
namespace torchfea
{
    struct Evaluation
    {
        double m_energy = 0;
        Vector m_residual;
        Sparse m_tangent;
        Sparse m_map;
        Eigen::MatrixXd m_load_derivative;
    };
} // namespace torchfea
