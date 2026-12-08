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
    public:
        /// Accepts a sparse COO or CSR tensor and the Python backend name.
        explicit SparseSolver(torch::Tensor p_matrix, const std::string &p_backend = "auto");
        ~SparseSolver();

        /// Assembles a square matrix from COO entries, summing duplicates.
        static SparseSolver from_coo(const torch::Tensor &p_indices, const torch::Tensor &p_values,
                                     int64_t p_size, const std::string &p_backend = "auto");
        /// Prepares reusable direct factors on demand.
        void factorize();
        /// Solves for a vector or columns of right-hand sides.
        [[nodiscard]] torch::Tensor solve(const torch::Tensor &p_rhs, const torch::Tensor &p_x0 = {},
                                         double p_tol = 1e-3, int64_t p_max_iter = 1500);

        torch::Tensor m_matrix;

    private:
        enum class Backend { automatic, pardiso, scipy, cg };
        class DirectFactors;
        class Pardiso;
        template <class Scalar> class SuperLU;

        std::atomic<Backend> m_backend;
        std::mutex m_lock;
        std::unique_ptr<DirectFactors> m_pardiso;
        std::unique_ptr<DirectFactors> m_superlu;

        /// Factorizes under the caller's lock.
        void _factorize();
        /// Releases PARDISO resources and applies the requested fallback policy.
        void _handle_pardiso_failure(const std::exception &p_error);
        /// Solves a CPU array using already prepared factors, or creates them.
        torch::Tensor _solve_array(const torch::Tensor &p_rhs);
        /// Solves one vector or a column batch on the RHS device.
        torch::Tensor _solve_cg(const torch::Tensor &p_rhs, const torch::Tensor &p_x0,
                               double p_tol, int64_t p_max_iter) const;
        /// Runs CG with the Python squared-relative-residual stopping rule.
        static torch::Tensor _cg_vector(const torch::Tensor &p_matrix, const torch::Tensor &p_b,
                                        torch::Tensor p_x, double p_tol, int64_t p_max_iter);
    };
} // namespace torchfea
