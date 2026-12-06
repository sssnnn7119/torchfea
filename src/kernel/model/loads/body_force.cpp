#include "model/loads/body_force.h"
#include "model/elements/reference_cell.h"
#include "model/part.h"

namespace torchfea
{
    size_t BodyForce::parameter_count() const
    {
        return 3;
    }

    void BodyForce::validate_target(const Load &p_load, const Part &p_part, size_t) const
    {
        if (!p_part.m_cells.contains(p_part.table_name(p_load.m_instance, p_load.m_set)))
            throw std::invalid_argument("Unknown load target " + p_load.m_set);
    }

    void BodyForce::mark_nodes(const Load &p_load, const Part &p_part, std::vector<bool> &p_active) const
    {
        for (const int node : p_part.m_cells.at(p_part.table_name(p_load.m_instance, p_load.m_set)))
            p_active[node] = true;
    }

    void BodyForce::initialize(const Load &p_load, const Part &p_part, const Tensor &p_reference)
    {
        const auto block_key = p_part.table_name(p_load.m_instance, p_load.m_set);
        const auto &cell = reference_cell(p_part.block_type(block_key));
        const auto [shape_values, shape_gradients] = cell.shape_functions();
        auto connectivity = at::tensor(p_part.m_cells.at(block_key), at::kLong)
                                      .view({-1, shape_values.size(1)})
                                      .to(p_reference.device());
        const auto volume_weights =
            shape_gradients.to(p_reference.device()).unsqueeze(1).matmul(p_reference.index({connectivity})).det() *
            at::tensor(cell.m_weights, at::kDouble).to(p_reference.device()).unsqueeze(1);
        m_nodal_weights = -at::einsum("ga,ge->ea", {shape_values.to(p_reference.device()), volume_weights});
        m_nodal_cells = {std::move(connectivity)};
    }

    /// Returns element nodal forces for the signed volume weights supplied by the caller.
    Tensor body_nodal_forces(const Tensor &p_density, const Tensor &p_weights, const Tensor &p_shapes)
    {
        return at::einsum("i,ge,gea->eai", {p_density, p_weights, p_shapes});
    }

    /// Associates each Cartesian component with its assembly row.
    Tensor cartesian_dofs(const Tensor &p_cells, int64_t p_start)
    {
        return p_start + 3 * p_cells.to(at::kLong).unsqueeze(-1) +
               at::arange(3, p_cells.options().dtype(at::kLong));
    }

    /// Integrates the force potential on current element coordinates.
    Tensor body_energy(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_density,
                       const Tensor &p_weights, const Tensor &p_shapes)
    {
        return (p_nodes.index({p_cells}) * body_nodal_forces(p_density, p_weights, p_shapes)).sum();
    }

    EnergyEvaluation BodyForce::evaluate(const Tensor &p_positions, size_t, int64_t p_first_cell,
                                         const Tensor &p_parameters, bool p_derivatives, bool p_tangent) const
    {
        const auto nodal_weights = m_nodal_weights.narrow(0, p_first_cell, p_positions.size(0));
        const auto nodal_force = nodal_weights.unsqueeze(-1) * p_parameters;
        EnergyEvaluation result;
        result.m_energy = (nodal_force * p_positions).sum({1, 2});
        if (p_derivatives)
        {
            result.m_residual = nodal_force.flatten(1);
            if (p_tangent)
            {
                const auto cell_dofs = result.m_residual.size(1);
                result.m_tangent = p_positions.new_zeros({1}).expand({p_positions.size(0), cell_dofs, cell_dofs});
            }
        }
        return result;
    }
} // namespace torchfea
