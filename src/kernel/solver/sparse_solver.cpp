#include "solver/sparse_solver.h"
#include "utils/tensor.h"
#include <ATen/core/grad_mode.h>
#include <torch/library.h>
#include <limits>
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

    void SparseSolver::factorize(const Tensor &p_tangent)
    {
        TORCH_CHECK_VALUE(p_tangent.is_sparse() && p_tangent.dim() == 2 && p_tangent.size(0) == p_tangent.size(1),
                          "Expected a square COO tangent");
        const auto matrix = p_tangent.detach().cpu().coalesce();
        constexpr auto capacity = std::numeric_limits<int>::max();
        TORCH_CHECK_VALUE(matrix.size(0) <= capacity && matrix._nnz() <= capacity,
                          "Direct sparse solve exceeds 32-bit capacity");
        const auto coordinate_data = matrix.indices();
        const auto value_data = matrix.values();
        const auto indices = coordinate_data.accessor<int64_t, 2>();
        const auto values = value_data.accessor<double, 1>();
        std::vector<Triplet> entries;
        entries.reserve(matrix._nnz());
        for (int64_t entry = 0; entry < matrix._nnz(); ++entry)
            entries.emplace_back(indices[0][entry], indices[1][entry], values[entry]);
        Sparse tangent(matrix.size(0), matrix.size(1));
        tangent.setFromTriplets(entries.begin(), entries.end());
        factorize_direct(tangent, is_symmetric(tangent));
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

    Tensor SparseSolver::solve(const Tensor &p_rhs) const
    {
        return solve_system(p_rhs, false);
    }

    Tensor SparseSolver::solve_transposed(const Tensor &p_rhs) const
    {
        return solve_system(p_rhs, true);
    }

    Tensor SparseSolver::solve_system(const Tensor &p_rhs, bool p_transpose) const
    {
        const auto host = p_rhs.cpu().contiguous();
        const Eigen::Map<const Vector> rhs(host.const_data_ptr<double>(), host.numel());
        const std::lock_guard lock(m_solve_mutex);
        Vector solution;
        if (!m_use_lu)
            solution = m_factor.solve(rhs);
        else if (p_transpose)
            solution = m_lu.transpose().solve(rhs);
        else
            solution = m_lu.solve(rhs);
        if ((m_use_lu ? m_lu.info() : m_factor.info()) != Eigen::Success || !solution.allFinite())
            throw std::runtime_error("Failed to solve the reduced linear system");
        return at::tensor(at::ArrayRef<double>(solution.data(), solution.size()), at::kDouble).to(p_rhs.device());
    }

    Tensor SparseSolver::newton_step(const Tensor &p_matrix, const Tensor &p_residual, double p_previous_alpha)
    {
        const auto matrix = p_matrix.coalesce();
        const auto indices = matrix.indices();
        const auto values = matrix.values();
        const auto rows = indices[0], columns = indices[1];
        const auto diagonal = at::nonzero(rows.eq(columns)).flatten();
        auto scale = at::zeros_like(p_residual).index_add(0, rows.index_select(0, diagonal),
                                                        values.index_select(0, diagonal)).abs().sqrt();
        scale = at::where(scale.eq(0), 1., scale);
        const auto scaled = at::sparse_coo_tensor(indices, values / scale.index_select(0, rows) /
                                                               scale.index_select(0, columns),
                                                  matrix.sizes(), values.options().layout(at::kSparse), true);
        const auto rhs = -p_residual / scale;
        if (!matrix.is_cuda())
        {
            factorize(scaled);
            return solve(rhs) / scale;
        }

        m_low_alpha_count = p_previous_alpha < 0.1 ? m_low_alpha_count + 1 : 0;
        const auto difference = (scaled - scaled.t()).coalesce();
        const bool symmetric = (difference.values().norm() <= 1e-12 * scaled.values().norm()).item<bool>();
        if (!symmetric || m_low_alpha_count > 5 || rhs.abs().max().item<double>() < 1e-2)
        {
            factorize(scaled);
            m_previous_direction = solve(rhs) / scale;
            m_low_alpha_count = 0;
        }
        else
        {
            const auto initial = m_previous_direction.defined() ? m_previous_direction * scale : at::zeros_like(rhs);
            m_previous_direction = conjugate_gradient(scaled.to_sparse_csr(), rhs, initial,
                                                      m_low_alpha_count ? 1e-5 : 1e-3,
                                                      m_low_alpha_count ? 3000 : 1200) / scale;
            if (!m_previous_direction.isfinite().all().item<bool>())
                throw std::runtime_error("dGC has nan or inf");
        }
        return m_previous_direction;
    }
} // namespace torchfea
