#pragma once
#include "solver/sparse_solver.h"
#include "utils/tensor.h"
#include <torch/custom_class.h>

namespace torchfea
{
    /// Adapts CSR tensors to the shared Eigen sparse factorization frontend.
    class SparseLUFactors : public torch::CustomClassHolder
    {
        SparseSolver m_solver;

      protected:
        /// Factors the supplied CSR matrix with the requested Eigen backend.
        /// @param[in] p_starts Zero-based CSR row offsets.
        /// @param[in] p_columns Zero-based sorted column indices.
        /// @param[in] p_values Real matrix entries.
        /// @param[in] p_backend Eigen factorization to use.
        SparseLUFactors(Tensor p_starts, Tensor p_columns, Tensor p_values, SparseBackend p_backend);

      public:
        /// Applies the retained factors to one or more right-hand sides.
        /// @param[in] p_rhs Vector or matrix of right-hand sides.
        /// @return Solution with the original shape, device and dtype.
        Tensor solve(const Tensor &p_rhs) const { return this->m_solver.solve(p_rhs); }
        /// Applies the retained factors to the transposed system.
        /// @param[in] p_rhs Vector or matrix of right-hand sides.
        /// @return Solution with the original shape, device and dtype.
        Tensor solve_transposed(const Tensor &p_rhs) const { return this->m_solver.solve_transposed(p_rhs); }
    };

    /// Exposes Eigen PardisoLU to native language bindings.
    class PardisoLU : public SparseLUFactors
    {
      public:
        /// Reports whether this build includes Eigen's oneMKL support.
        static bool available();
        /// Factors canonical CSR arrays through Eigen PardisoLU.
        /// @param[in] p_starts Zero-based CSR row starts.
        /// @param[in] p_columns Sorted CSR column indices.
        /// @param[in] p_values Real matrix entries.
        PardisoLU(Tensor p_starts, Tensor p_columns, Tensor p_values);
    };

    /// Exposes the portable Eigen SparseLU backend to native language bindings.
    class EigenSparseLU : public SparseLUFactors
    {
      public:
        /// Factors canonical CSR arrays through Eigen SparseLU.
        /// @param[in] p_starts Zero-based CSR row starts.
        /// @param[in] p_columns Sorted CSR column indices.
        /// @param[in] p_values Real matrix entries.
        EigenSparseLU(Tensor p_starts, Tensor p_columns, Tensor p_values);
    };
} // namespace torchfea
