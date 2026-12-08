#include "solver/pardiso_lu.h"
#include "torchfea.h"

namespace torchfea
{
    SparseLUFactors::SparseLUFactors(Tensor p_starts, Tensor p_columns, Tensor p_values, SparseBackend p_backend)
        : m_solver(p_backend)
    {
        TORCH_CHECK_VALUE(p_starts.dim() == 1 && p_starts.numel() > 0 && p_columns.dim() == 1 &&
                              p_columns.sizes() == p_values.sizes() && p_values.is_floating_point(),
                          "Invalid real CSR matrix arrays");
        const auto rows = p_starts.numel() - 1;
        const auto starts = p_starts.to(at::kCPU, at::kLong).contiguous();
        const auto columns = p_columns.to(at::kCPU, at::kLong).contiguous();
        const auto values = p_values.to(at::kCPU, at::kDouble).contiguous();
        at::_validate_sparse_csr_tensor_args(starts, columns, values, {rows, rows});
        const auto matrix = at::sparse_csr_tensor(starts, columns, values, {rows, rows}, values.options().layout(at::kSparseCsr));
        this->m_solver.factorize(matrix.to_sparse_coo());
    }

    bool PardisoLU::available()
    {
#ifdef TORCHFEA_USE_PARDISO
        return true;
#else
        return false;
#endif
    }

    PardisoLU::PardisoLU(Tensor p_starts, Tensor p_columns, Tensor p_values)
        : SparseLUFactors(std::move(p_starts), std::move(p_columns), std::move(p_values), SparseBackend::Pardiso) {}

    EigenSparseLU::EigenSparseLU(Tensor p_starts, Tensor p_columns, Tensor p_values)
        : SparseLUFactors(std::move(p_starts), std::move(p_columns), std::move(p_values), SparseBackend::Eigen) {}

    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.class_<PardisoLU>("PardisoLU")
            .def(torch::init<Tensor, Tensor, Tensor>())
            .def("solve", [](const c10::intrusive_ptr<PardisoLU> &p_self, const Tensor &p_rhs) { return p_self->solve(p_rhs); })
            .def("solve_transposed", [](const c10::intrusive_ptr<PardisoLU> &p_self, const Tensor &p_rhs) { return p_self->solve_transposed(p_rhs); });
        m.class_<EigenSparseLU>("EigenSparseLU")
            .def(torch::init<Tensor, Tensor, Tensor>())
            .def("solve", [](const c10::intrusive_ptr<EigenSparseLU> &p_self, const Tensor &p_rhs) { return p_self->solve(p_rhs); })
            .def("solve_transposed", [](const c10::intrusive_ptr<EigenSparseLU> &p_self, const Tensor &p_rhs) { return p_self->solve_transposed(p_rhs); });
    }
} // namespace torchfea

bool torchfea_pardiso_lu_available(void)
{
    return torchfea::PardisoLU::available();
}
