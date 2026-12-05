#pragma once
#include <Eigen/Sparse>
namespace torchfea
{
    using Sparse = Eigen::SparseMatrix<double>;
    using Triplet = Eigen::Triplet<double>;
    using Vector = Eigen::VectorXd;
} // namespace torchfea
