#include "solver/sparse_solver.h"
#include "solver/conjugate_gradient.h"
#include <stdexcept>

namespace torchfea
{
    void SparseSolver::factorize(const Sparse &p_tangent)
    {
        m_factor.compute(p_tangent);
        if (m_factor.info() != Eigen::Success)
        {
            throw std::runtime_error("Failed to factorize the stiffness matrix");
        }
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
        if (!p_device.is_cuda())
        {
            factorize(p_matrix);
            return solve(rhs).cwiseQuotient(scale);
        }
        m_low_alpha_count = p_previous_alpha < 0.1 ? m_low_alpha_count + 1 : 0;
        if (m_low_alpha_count > 5 || rhs.lpNorm<Eigen::Infinity>() < 1e-2)
        {
            factorize(p_matrix);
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

    Vector SparseSolver::solve(const Vector &p_rhs) const
    {
        const std::lock_guard lock(m_solve_mutex);
        const Vector solution = m_factor.solve(p_rhs);
        if (m_factor.info() != Eigen::Success || !solution.allFinite())
        {
            throw std::runtime_error("Failed to solve the reduced linear system");
        }
        return solution;
    }
} // namespace torchfea
