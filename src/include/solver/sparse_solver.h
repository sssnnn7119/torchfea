#pragma once

#include <torch/types.h>

#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <string>

namespace torchfea
{
    /// Solves one fixed sparse square matrix for one or more right-hand sides.
    class SparseSolver
    {
        /// Algorithm chosen for the next factorization or iterative solve.
        enum class Backend
        {
            /// Select the direct solver using the architecture and matrix dtype.
            automatic,
            /// Use the PARDISO runtime for a double-precision system.
            pardiso,
            /// Use Eigen::SparseLU for the Python-compatible scipy selector.
            scipy,
            /// Solve iteratively with conjugate gradients.
            cg
        };

    public:
        /// Square sparse system matrix.
        torch::Tensor m_matrix;

        /// Accepts a sparse COO or CSR tensor and the Python backend name.
        ///
        /// @param[in] p_matrix Square sparse system matrix.
        /// @param[in] p_backend Backend selector: auto, pardiso, scipy or cg.
        explicit SparseSolver(torch::Tensor p_matrix, const std::string &p_backend = "auto");

        /// Releases the cached direct solver and its factorization.
        ~SparseSolver();

        /// Returns the requested backend before factorization and actual backend afterwards.
        ///
        /// @return auto, pardiso, sparselu or cg.
        std::string get_backend() const;

        /// Assembles a square matrix from COO entries, summing duplicates.
        ///
        /// @param[in] p_indices Zero-based COO row and column indices [2, nnz].
        /// @param[in] p_values Matrix coefficients [nnz] corresponding to the COO entries.
        /// @param[in] p_size Number of rows and columns in the square system.
        /// @param[in] p_backend Backend selector: auto, pardiso, scipy or cg.
        /// @return Solver retaining the assembled sparse matrix.
        static SparseSolver from_coo(const torch::Tensor &p_indices,
                                     const torch::Tensor &p_values,
                                     int64_t p_size,
                                     const std::string &p_backend = "auto");

        /// Reports the loaded MKL path or the paths and loader errors from discovery.
        ///
        /// @return Diagnostic for this process's cached PARDISO runtime lookup.
        static std::string pardiso_diagnostic();

        /// Prepares reusable direct factors on demand.
        void factorize();

        /// Solves for a vector or columns of right-hand sides.
        ///
        /// @param[in] p_rhs Right-hand side vector or matrix with right-hand sides in columns.
        /// @param[in] p_x0 Optional initial solution for conjugate gradients.
        /// @param[in] p_tol Tolerance for the iterative convergence test.
        /// @param[in] p_max_iter Upper bound on conjugate-gradient iterations.
        /// @return Solution vector or matrix with right-hand sides in columns.
        [[nodiscard]] torch::Tensor solve(const torch::Tensor &p_rhs,
                                          const torch::Tensor &p_x0 = {},
                                          double p_tol = 1e-3,
                                          int64_t p_max_iter = 1500);

    private:
        class DirectFactors;
        class Pardiso;
        template <class Scalar>
        class SparseLU;

        /// Active backend, including any automatic fallback.
        std::atomic<Backend> m_backend;

        /// Serializes factorization and use of the cached direct solver.
        mutable std::mutex m_lock;

        /// Reusable PARDISO direct factors.
        std::unique_ptr<DirectFactors> m_pardiso;

        /// Reusable SparseLU direct factors.
        std::unique_ptr<DirectFactors> m_sparse_lu;

        /// Factorizes under the caller's lock.
        void _factorize();

        /// Releases PARDISO resources and applies the requested fallback policy.
        ///
        /// @param[in] p_error Exception reported by the PARDISO backend.
        void _handle_pardiso_failure(const std::exception &p_error);

        /// Solves a CPU array using already prepared factors, or creates them.
        ///
        /// @param[in] p_rhs Right-hand side vector or matrix with right-hand sides in columns.
        /// @return Solution of the CPU right-hand sides using reusable direct factors.
        torch::Tensor _solve_array(const torch::Tensor &p_rhs);

        /// Solves one vector or a column batch on the RHS device.
        ///
        /// @param[in] p_rhs Right-hand side vector or matrix with right-hand sides in columns.
        /// @param[in] p_x0 Optional initial solution for conjugate gradients.
        /// @param[in] p_tol Tolerance for the iterative convergence test.
        /// @param[in] p_max_iter Upper bound on conjugate-gradient iterations.
        /// @return Approximate solution on the right-hand side device.
        torch::Tensor _solve_cg(const torch::Tensor &p_rhs,
                                const torch::Tensor &p_x0,
                                double p_tol,
                                int64_t p_max_iter) const;

        /// Runs CG with the Python squared-relative-residual stopping rule.
        ///
        /// @param[in] p_matrix Square sparse system matrix.
        /// @param[in] p_b Right-hand side of a single linear system.
        /// @param[in] p_x Initial solution vector.
        /// @param[in] p_tol Tolerance for the iterative convergence test.
        /// @param[in] p_max_iter Upper bound on conjugate-gradient iterations.
        /// @return Approximate solution of the single right-hand side.
        static torch::Tensor _cg_vector(const torch::Tensor &p_matrix,
                                        const torch::Tensor &p_b,
                                        torch::Tensor p_x,
                                        double p_tol,
                                        int64_t p_max_iter);
    };
}  // namespace torchfea
