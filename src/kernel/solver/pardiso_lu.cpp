#include "utils/tensor.h"
#include "torchfea.h"
#include <torch/custom_class.h>
#ifdef TORCHFEA_USE_PARDISO
#include <Eigen/PardisoSupport>

namespace torchfea
{
    namespace
    {
        /// Retains the general, nonsymmetric LU factors across right-hand sides.
        class PardisoLU : public torch::CustomClassHolder
        {
            using Csr = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;
            Eigen::PardisoLU<Csr> m_solver;
            Eigen::Index m_rows;
            std::mutex m_mutex;

          public:
            /// Factorizes a compressed sparse row matrix with PARDISO.
            ///
            /// @param[in] p_starts Starts.
            /// @param[in] p_columns Column indices in the requested order.
            /// @param[in] p_values Values corresponding to the entries in index order.
            PardisoLU(Tensor p_starts, Tensor p_columns, Tensor p_values)
            {
                TORCH_CHECK(p_starts.device().is_cpu() && p_columns.device().is_cpu() &&
                                p_values.device().is_cpu(),
                            "PARDISO requires CPU sparse arrays");
                TORCH_CHECK(p_starts.dim() == 1 && p_starts.numel() > 0 && p_columns.dim() == 1 &&
                                p_columns.sizes() == p_values.sizes() &&
                                p_values.scalar_type() == at::kDouble && p_values.numel() <= INT_MAX &&
                                p_starts.numel() - 1 <= INT_MAX,
                            "Invalid PARDISO CSR input");
                const auto n = p_starts.numel() - 1;
                at::_validate_sparse_csr_tensor_args(p_starts, p_columns, p_values, {n, n});
                const auto starts = p_starts.to(at::kInt).contiguous(),
                           columns = p_columns.to(at::kInt).contiguous(), values = p_values.contiguous();
                m_rows = n;
                Eigen::Map<const Csr> view(n, n, values.numel(), starts.const_data_ptr<int>(),
                                           columns.const_data_ptr<int>(), values.const_data_ptr<double>());
                m_solver.compute(view);
                TORCH_CHECK(m_solver.info() == Eigen::Success, "PARDISO LU factorization failed");
            }
            /// Applies the stored factorization to a right-hand side.
            ///
            /// @param[in] p_rhs Right-hand side of the linear system.
            /// @return Solution in the ordering of the right-hand side.
            Tensor solve(Tensor p_rhs)
            {
                TORCH_CHECK(p_rhs.device().is_cpu() && (p_rhs.dim() == 1 || p_rhs.dim() == 2) &&
                                p_rhs.size(0) == m_rows,
                            "Invalid PARDISO right-hand side");
                const auto columns = p_rhs.dim() == 1 ? 1 : p_rhs.size(1);
                const auto rhs =
                    p_rhs.to(at::kDouble).reshape({m_rows, columns}).transpose(0, 1).contiguous();
                auto result = at::empty_like(rhs);
                const Eigen::Map<const Eigen::MatrixXd> input(rhs.const_data_ptr<double>(), m_rows, columns);
                Eigen::Map<Eigen::MatrixXd> output(result.mutable_data_ptr<double>(), m_rows, columns);
                const std::lock_guard lock(m_mutex);
                output = m_solver.solve(input);
                TORCH_CHECK(m_solver.info() == Eigen::Success && output.allFinite(),
                            "PARDISO LU solve failed");
                return result.transpose(0, 1).reshape(p_rhs.sizes());
            }
        };
        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.class_<PardisoLU>("PardisoLU")
                .def(torch::init<Tensor, Tensor, Tensor>())
                .def("solve", &PardisoLU::solve);
        }
    } // namespace
} // namespace torchfea
#endif

bool torchfea_pardiso_lu_available(void)
{
#ifdef TORCHFEA_USE_PARDISO
    return true;
#else
    return false;
#endif
}
