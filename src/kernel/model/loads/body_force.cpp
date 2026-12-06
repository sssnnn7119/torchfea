#include "model/loads/body_force.h"
#include "model/part.h"
#include "model/elements/reference_cell.h"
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

    std::vector<ContinuousLoad::Component> BodyForce::integration_blocks(const Load &p_load, const Part &p_part,
                                                                           const Tensor &p_reference) const
    {
        const auto key = p_part.table_name(p_load.m_instance, p_load.m_set);
        std::vector<Component> blocks;
        for (int axis = 0; axis < 3; ++axis)
            blocks.push_back({std::make_unique<BodyForceBlock>(p_part.block_type(key), p_part.m_cells.at(key),
                                                              p_reference, axis), axis});
        return blocks;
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
    BodyForceBlock::BodyForceBlock(const std::string &p_type, const std::vector<int32_t> &p_indices,
                                   const Tensor &p_reference, int p_axis)
        : m_axis(p_axis)
    {
        const auto &cell = reference_cell(p_type);
        const auto [shape, gradient] = cell.shape_functions();
        initialize_connectivity(at::tensor(p_indices, at::kLong).view({-1, shape.size(1)}).to(p_reference.device()));
        const auto volume =
            gradient.to(p_reference.device()).unsqueeze(1).matmul(p_reference.index({cells()})).det() *
            at::tensor(cell.m_weights, at::kDouble).to(p_reference.device()).unsqueeze(1);
        m_nodal_weights = -at::einsum("ga,ge->ea", {shape.to(p_reference.device()), volume});
    }
    CellResponse BodyForceBlock::evaluate(const Tensor &p_positions, int64_t p_first_cell, bool p_derivatives,
                                          bool p_tangent) const
    {
        CellResponse result;
        const auto weights = m_nodal_weights.narrow(0, p_first_cell, p_positions.size(0));
        result.m_energy = (weights * p_positions.select(2, m_axis)).sum(1);
        if (p_derivatives)
        {
            const auto unit = at::eye(3, p_positions.options())[m_axis];
            result.m_residual = (weights.unsqueeze(2) * unit).flatten(1);
            if (p_tangent)
                result.m_tangent = p_positions.new_zeros({1}).expand(
                    {p_positions.size(0), result.m_residual.size(1), result.m_residual.size(1)});
        }
        return result;
    }
} // namespace torchfea
