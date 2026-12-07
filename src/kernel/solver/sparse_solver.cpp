#include "solver/sparse_solver.h"
#include "utils/tensor.h"
#include <ATen/core/grad_mode.h>
#include <torch/library.h>
#include <stdexcept>

namespace torchfea
{
    namespace
    {
        /// Tests the full matrix without discarding entries in either triangle.
        /// @param[in] p_matrix Sparse real coefficient matrix.
        /// @return Whether the coefficient matrix is symmetric to the scalar's numerical tolerance.
        bool is_symmetric(const Sparse &p_matrix)
        {
            const Sparse transpose = p_matrix.transpose();
            return p_matrix.isApprox(transpose);
        }

        /// Solves one right-hand side, using the Hermitian inner product for complex systems.
        Tensor solve_column(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                            double p_tolerance, int64_t p_max_iterations)
        {
            const auto norm_squared = at::real(at::vdot(p_rhs, p_rhs));
            if (norm_squared.item<double>() == 0)
                return at::zeros_like(p_rhs);
            auto solution = p_initial;
            auto residual = p_rhs - at::mm(p_matrix, solution.unsqueeze(1)).squeeze(1);
            auto direction = residual;
            auto squared = at::real(at::vdot(residual, residual));
            const auto threshold = p_tolerance * norm_squared;
            for (int64_t iteration = 0; iteration < p_max_iterations; ++iteration)
            {
                if ((squared <= threshold).item<bool>())
                    break;
                const auto image = at::mm(p_matrix, direction.unsqueeze(1)).squeeze(1);
                const auto step = squared / at::real(at::vdot(direction, image));
                solution = solution + step * direction;
                residual = residual - step * image;
                const auto next = at::real(at::vdot(residual, residual));
                direction = residual + (next / squared) * direction;
                squared = next;
            }
            return solution;
        }

        /// Solves sparse linear systems with conjugate gradients.
        /// @param[in] p_matrix Square coefficient matrix.
        /// @param[in] p_rhs One column or a matrix of right-hand sides.
        /// @param[in] p_initial Initial guesses with the same shape as the right-hand sides.
        /// @param[in] p_tolerance Relative tolerance on the squared residual norm.
        /// @param[in] p_max_iterations Maximum iterations per right-hand side.
        /// @return Solutions in right-hand-side order.
        Tensor conjugate_gradient(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                                  double p_tolerance, int64_t p_max_iterations)
        {
            at::NoGradGuard guard;
            TORCH_CHECK_VALUE(p_initial.sizes() == p_rhs.sizes(),
                              "CG initial guess must have the same shape as the right-hand side");
            TORCH_CHECK_VALUE((p_rhs.dim() == 1 || p_rhs.dim() == 2) && p_matrix.dim() == 2 &&
                                  p_matrix.size(0) == p_rhs.size(0) && p_matrix.size(1) == p_rhs.size(0),
                              "Invalid CG dimensions");
            TORCH_CHECK_VALUE(p_tolerance >= 0 && p_max_iterations >= 0,
                              "CG requires nonnegative max_iter and tol");
            if (p_rhs.dim() == 1)
                return solve_column(p_matrix, p_rhs, p_initial, p_tolerance, p_max_iterations);
            auto result = at::empty_like(p_rhs);
            for (int64_t column = 0; column < p_rhs.size(1); ++column)
                result.select(1, column).copy_(solve_column(p_matrix, p_rhs.select(1, column),
                                                            p_initial.select(1, column), p_tolerance,
                                                            p_max_iterations));
            return result;
        }
        /// Adapts a public RHS and optional initial guess to the matrix solve precision and device.
        Tensor solve_cg(const Tensor &p_matrix, const Tensor &p_rhs, const std::optional<Tensor> &p_initial,
                        c10::Device p_device, double p_tolerance, int64_t p_max_iterations, bool p_preserve_dtype)
        {
            auto dtype = at::promote_types(p_matrix.scalar_type(), p_rhs.scalar_type());
            if (!c10::isFloatingType(dtype) && !c10::isComplexType(dtype))
                dtype = c10::get_default_dtype_as_scalartype();
            const auto rhs = p_rhs.to(p_device, dtype);
            const auto initial = p_initial ? p_initial->to(rhs).clone() : at::zeros_like(rhs);
            auto result = conjugate_gradient(p_matrix.to(p_device, dtype), rhs, initial, p_tolerance, p_max_iterations);
            if (p_preserve_dtype && p_rhs.is_floating_point() && result.is_floating_point())
                return result.to(at::kCPU, p_rhs.scalar_type());
            return result.cpu();
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("solve_cg", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(solve_cg)));
            m.def("conjugate_gradient(Tensor matrix, Tensor rhs, Tensor initial, float tol, int max_iter) -> "
                  "Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(conjugate_gradient)));
        }
    } // namespace

    void SparseSolver::factorize(const Sparse &p_tangent)
    {
        factorize_direct(p_tangent, is_symmetric(p_tangent));
    }

    void SparseSolver::factorize_direct(const Sparse &p_tangent, bool p_symmetric)
    {
        m_use_lu = true;
        if (p_symmetric)
        {
            m_factor.compute(p_tangent);
            if (m_factor.info() == Eigen::Success)
            {
                m_use_lu = false;
                return;
            }
        }
        m_lu.compute(p_tangent);
        if (m_lu.info() != Eigen::Success)
            throw std::runtime_error("Failed to factorize the stiffness matrix");
    }

    Vector SparseSolver::solve(const Vector &p_rhs) const
    {
        return solve_system(p_rhs, false);
    }

    Vector SparseSolver::solve_transposed(const Vector &p_rhs) const
    {
        return solve_system(p_rhs, true);
    }

    Vector SparseSolver::solve_system(const Vector &p_rhs, bool p_transpose) const
    {
        const std::lock_guard lock(m_solve_mutex);
        Vector solution;
        if (!m_use_lu)
            solution = m_factor.solve(p_rhs);
        else if (p_transpose)
            solution = m_lu.transpose().solve(p_rhs);
        else
            solution = m_lu.solve(p_rhs);
        if ((m_use_lu ? m_lu.info() : m_factor.info()) != Eigen::Success || !solution.allFinite())
        {
            throw std::runtime_error("Failed to solve the reduced linear system");
        }
        return solution;
    }

    // The reference solver selects CG or direct factorization after symmetric diagonal scaling.
    Vector SparseSolver::newton_step(Sparse &p_matrix, const Vector &p_residual, c10::Device p_device,
                                     double p_previous_alpha)
    {
        Vector scale = p_matrix.diagonal().cwiseAbs().cwiseSqrt();
        for (auto &value : scale)
            if (value == 0)
                value = 1;
        for (int col = 0; col < p_matrix.outerSize(); ++col)
            for (Sparse::InnerIterator entry(p_matrix, col); entry; ++entry)
                entry.valueRef() /= scale[entry.row()] * scale[col];
        const Vector rhs = -p_residual.cwiseQuotient(scale);
        const bool symmetric = is_symmetric(p_matrix);
        if (!p_device.is_cuda() || !symmetric)
        {
            factorize_direct(p_matrix, symmetric);
            return solve(rhs).cwiseQuotient(scale);
        }
        m_low_alpha_count = p_previous_alpha < 0.1 ? m_low_alpha_count + 1 : 0;
        if (m_low_alpha_count > 5 || rhs.lpNorm<Eigen::Infinity>() < 1e-2)
        {
            factorize_direct(p_matrix, symmetric);
            m_previous_direction = solve(rhs).cwiseQuotient(scale);
            m_low_alpha_count = 0;
        }
        else
        {
            const Eigen::SparseMatrix<double, Eigen::RowMajor> csr = p_matrix;
            const auto starts =
                at::tensor(at::ArrayRef<int>(csr.outerIndexPtr(), csr.rows() + 1), at::kInt).to(p_device);
            const auto columns =
                at::tensor(at::ArrayRef<int>(csr.innerIndexPtr(), csr.nonZeros()), at::kInt).to(p_device);
            const auto values =
                at::tensor(at::ArrayRef<double>(csr.valuePtr(), csr.nonZeros()), at::kDouble).to(p_device);
            const auto matrix = at::sparse_csr_tensor(starts, columns, values, {csr.rows(), csr.cols()},
                                                      values.options().layout(at::kSparseCsr));
            const auto device_rhs =
                at::tensor(at::ArrayRef<double>(rhs.data(), rhs.size()), at::kDouble).to(p_device);
            Vector initial = Vector::Zero(rhs.size());
            if (m_previous_direction.size())
                initial = m_previous_direction.cwiseProduct(scale);
            const auto guess =
                at::tensor(at::ArrayRef<double>(initial.data(), initial.size()), at::kDouble).to(p_device);
            const auto step = conjugate_gradient(matrix, device_rhs, guess, m_low_alpha_count ? 1e-5 : 1e-3,
                                                 m_low_alpha_count ? 3000 : 1200)
                                  .cpu()
                                  .contiguous();
            m_previous_direction =
                Eigen::Map<const Vector>(step.const_data_ptr<double>(), rhs.size()).cwiseQuotient(scale);
            if (!m_previous_direction.allFinite())
                throw std::runtime_error("dGC has nan or inf");
        }
        return m_previous_direction;
    }
} // namespace torchfea
