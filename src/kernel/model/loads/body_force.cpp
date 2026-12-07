#include "model/loads/body_force.h"
#include "model/assembly/analysis.h"
#include "model/elements/reference_cell.h"
#include "model/part.h"
#include <algorithm>

namespace torchfea
{
    BodyForce::BodyForce(std::string p_instance, std::string p_element, Tensor p_density)
        : ContinuousLoad(LoadKind::body_force, std::move(p_density)), m_instance(std::move(p_instance)), m_element(std::move(p_element))
    {
    }

    void BodyForce::describe_target(Load &p_definition) const
    {
        p_definition.m_instance = m_instance;
        p_definition.m_set = m_element;
    }

    void BodyForce::validate_target(const Part &p_part, size_t) const
    {
        if (!p_part.m_cells.contains(p_part.table_name(m_instance, m_element)))
            throw std::invalid_argument("Unknown load target " + m_element);
    }

    void BodyForce::mark_dofs(const Part &p_part, std::vector<bool> &p_active) const
    {
        for (const int node : p_part.m_cells.at(p_part.table_name(m_instance, m_element)))
            std::fill_n(p_active.begin() + 3 * node, 3, true);
    }

    void BodyForce::initialize(const AssemblyAnalysis &p_assembly)
    {
        const auto &part = p_assembly.part();
        const auto &reference = p_assembly.reference_nodes();
        const auto block_key = part.table_name(m_instance, m_element);
        const auto &cell = reference_cell(part.block_type(block_key));
        const auto [shape_values, shape_gradients] = cell.shape_functions();
        const auto connectivity = at::tensor(part.m_cells.at(block_key), at::kLong)
                                      .view({-1, shape_values.size(1)})
                                      .to(reference.device());
        const auto reference_positions = reference.index({connectivity});
        const auto volume_weights =
            shape_gradients.to(reference.device()).unsqueeze(1).matmul(reference_positions).det() *
            at::tensor(cell.m_weights, at::kDouble).to(reference.device()).unsqueeze(1);
        m_nodal_weights = -at::einsum("ga,ge->ea", {shape_values.to(reference.device()), volume_weights});
        m_dof_indices = (3 * connectivity.unsqueeze(-1) + at::arange(3, connectivity.options())).flatten();
        m_reference_positions = reference_positions.flatten();
    }

    EquilibriumContribution BodyForce::assemble_rgc(const Tensor &, bool) const
    {
        return {{m_dof_indices, (m_nodal_weights.unsqueeze(-1) * parameters()).flatten()}, {}};
    }

    Tensor BodyForce::potential_energy(const Tensor &p_rgc) const
    {
        const auto positions = m_reference_positions + p_rgc.index_select(0, m_dof_indices);
        const auto nodal_force = (m_nodal_weights.unsqueeze(-1) * parameters()).flatten();
        return nodal_force.dot(positions);
    }
} // namespace torchfea
