#include "solver/static/jacobian.h"
#include "model/assembly/potential.h"
#include "solver/sparse_solver.h"
#include <torch/csrc/autograd/autograd.h>

namespace torchfea
{
    namespace
    {
        Evaluation evaluate(const Assembly &p_assembly, const Tensor &p_gc)
        {
            Potential potential(p_assembly);
            TORCH_CHECK_VALUE(p_gc.device().is_cpu() && p_gc.scalar_type() == at::kDouble &&
                                  p_gc.dim() == 1 && p_gc.numel() == potential.size(),
                              "Invalid equilibrium coordinates");
            const auto gc = p_gc.contiguous();
            return potential.evaluate(Eigen::Map<const Vector>(gc.const_data_ptr<double>(), gc.numel()),
                                      true);
        }
    } // namespace

    std::tuple<Tensor, Tensor, Tensor> reduced_stiffness(const Assembly &p_assembly, const Tensor &p_gc)
    {
        const auto state = evaluate(p_assembly, p_gc);
        const auto &matrix = state.m_tangent;
        auto indices = at::empty({2, matrix.nonZeros()}, at::kLong);
        auto rows = indices.accessor<int64_t, 2>();
        int64_t entry = 0;
        for (int col = 0; col < matrix.outerSize(); ++col)
            for (Sparse::InnerIterator value(matrix, col); value; ++value, ++entry)
            {
                rows[0][entry] = value.row();
                rows[1][entry] = value.col();
            }
        return {
            at::tensor(at::ArrayRef<double>(state.m_residual.data(), state.m_residual.size()), at::kDouble),
            indices, at::tensor(at::ArrayRef<double>(matrix.valuePtr(), matrix.nonZeros()), at::kDouble)};
    }

    Tensor load_jacobian(const Assembly &p_assembly, const Tensor &p_gc, at::IntArrayRef p_columns)
    {
        at::AutoGradMode grad(true);
        auto tangent = evaluate(p_assembly, p_gc).m_tangent;
        SparseSolver solver;
        solver.factorize(tangent);
        auto result = at::empty({p_gc.numel(), static_cast<int64_t>(p_columns.size())}, p_gc.options());
        if (p_columns.empty())
            return result;

        const auto values = p_assembly.load_parameters();
        const auto loads = at::tensor(values, at::kDouble).set_requires_grad(true);
        const auto gc = p_gc.detach().set_requires_grad(true);
        // BodyForce integrates its nodal values during initialize(). The reference JVP
        // replaces the live load parameters after initialization, leaving that integral fixed.
        std::vector<uint8_t> cached;
        for (const auto &load : p_assembly.m_loads)
            cached.insert(cached.end(), load.m_parameters.size(), load.m_kind == LoadKind::body_force);
        const auto effective = at::where(at::tensor(cached, at::kByte).to(at::kBool), loads.detach(), loads);
        const auto residual =
            p_assembly.assemble_force(gc, points(p_assembly.m_instance.m_part->m_nodes), effective);
        const auto seed = at::zeros_like(gc).set_requires_grad(true);
        // Reverse-over-reverse JVP, as in torch.autograd.functional.jvp in the reference solver.
        const auto weighted = torch::autograd::grad({residual}, {loads}, {seed}, true, true).front();
        for (size_t col = 0; col < p_columns.size(); ++col)
        {
            const auto index = p_columns[col];
            TORCH_CHECK_INDEX(index >= 0 && index < loads.numel(), "Invalid load column");
            const auto rhs = torch::autograd::grad({weighted[index]}, {seed}, {}, true).front().contiguous();
            const Vector solution =
                solver.solve(-Eigen::Map<const Vector>(rhs.const_data_ptr<double>(), gc.numel()));
            result.select(1, col).copy_(
                at::from_blob(const_cast<double *>(solution.data()), {gc.numel()}, at::kDouble));
        }
        return result;
    }
} // namespace torchfea
