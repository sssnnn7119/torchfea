#pragma once
#include "solver/sparse_solver.h"

namespace torchfea
{
    struct PressureAdjoint
    {
        SparseSolver m_solver;
        Sparse m_map;
        Eigen::MatrixXd m_load_derivative;
    };
} // namespace torchfea
