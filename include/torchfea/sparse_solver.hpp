#pragma once

#include "tensor.hpp"

namespace torchfea::api
{
    /// Sparse matrix factorization and reusable solves.
    class SparseSolver : public detail::Handle<torchfea_handle_sparse_solver, torchfea_destroy_SparseSolver>
    {
    public:
        using Handle::Handle;

        /// Creates a sparse solver for a square matrix.
        /// @param[in] p_matrix Sparse matrix accepted by the native solver.
        /// @param[in] p_backend Native backend name or nullptr for automatic selection.
        explicit SparseSolver(const Tensor &p_matrix, const char *p_backend = nullptr)
            : Handle(detail::output<torchfea_handle_sparse_solver *>(torchfea_create_SparseSolver, p_matrix.get(),
                                                                     p_backend))
        {
        }

        /// Reports the native MKL discovery result.
        /// @return An independent copy of the text.
        [[nodiscard]] static std::string pardiso_diagnostic()
        {
            return detail::text(detail::output<const char *>(torchfea_function_SparseSolver_pardiso_diagnostic));
        }

        /// Constructs a sparse solver from a square COO matrix.
        /// @param[in] p_indices Int64 row and column indices [2,nnz].
        /// @param[in] p_values Floating coefficients [nnz].
        /// @param[in] p_size Matrix dimension.
        /// @param[in] p_backend Native backend name or nullptr for automatic selection.
        /// @return An owned SparseSolver handle.
        [[nodiscard]] static SparseSolver from_coo(const Tensor &p_indices, const Tensor &p_values, std::int64_t p_size,
                                                   const char *p_backend = nullptr)
        {
            return SparseSolver(detail::output<torchfea_handle_sparse_solver *>(
                torchfea_function_SparseSolver_from_coo, p_indices.get(), p_values.get(), p_size, p_backend));
        }

        /// Reports the selected linear backend.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_backend() const
        {
            return detail::text(detail::output<const char *>(torchfea_function_SparseSolver_get_backend, this->get()));
        }

        /// Prepares the matrix factors for repeated solves.
        void factorize() { detail::check(torchfea_function_SparseSolver_factorize(this->get())); }

        /// Solves for one or more right-hand sides.
        /// @param[in] p_rhs Right-hand side [n] or [n,k].
        /// @param[in] p_x0 CG starting value or nullptr.
        /// @param[in] p_tolerance CG tolerance.
        /// @param[in] p_max_iterations CG iteration limit.
        /// @return Solve tensor.
        [[nodiscard]] Tensor solve(const Tensor &p_rhs, const Tensor *p_x0 = nullptr, double p_tolerance = 1e-3,
                                   std::int64_t p_max_iterations = 1500)
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_SparseSolver_solve, this->get(),
                                                                   p_rhs.get(), p_x0 ? p_x0->get() : nullptr,
                                                                   p_tolerance, p_max_iterations));
        }
    };
}
