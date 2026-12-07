#include "model/loads/body_force.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include "model/elements/reference_cell.h"
#include "model/part.h"
#include <algorithm>

namespace torchfea
{
    BodyForce::BodyForce(std::string instance_name, std::string element_name, Tensor force_density)
        : ContinuousLoad(std::move(force_density)), _instance_name(std::move(instance_name)),
          _element_name(std::move(element_name))
    {
    }

    std::map<std::string, c10::IValue> BodyForce::_serialize() const
    {
        auto fields = BaseLoad::_serialize();
        fields.emplace("_instance_name", _instance_name);
        fields.emplace("_element_name", _element_name);
        return fields;
    }

    void BodyForce::validate_target(const PlacedMesh &p_part, size_t) const
    {
        if (!p_part.m_cells.contains(p_part.table_name(_instance_name, _element_name)))
            throw std::invalid_argument("Unknown load target " + _element_name);
    }

    void BodyForce::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        for (const int node : p_part.m_cells.at(p_part.table_name(_instance_name, _element_name)))
            std::fill_n(p_active.begin() + 3 * node, 3, true);
    }

    void BodyForce::initialize(const AssemblyAnalysis &p_assembly)
    {
        const auto &part = p_assembly.placed_mesh();
        const auto &reference = p_assembly.reference_nodes();
        const auto block_key = part.table_name(_instance_name, _element_name);
        const auto &cell = reference_cell(part.block_type(block_key));
        const auto [shape_values, shape_gradients] = cell.shape_functions();
        const auto connectivity = at::tensor(part.m_cells.at(block_key), at::kLong)
                                      .view({-1, shape_values.size(1)})
                                      .to(reference.device());
        const auto reference_positions = reference.index({connectivity});
        const auto volume_weights =
            shape_gradients.to(reference.device()).unsqueeze(1).matmul(reference_positions).det() *
            at::tensor(cell.m_weights, at::kDouble).to(reference.device()).unsqueeze(1);
        m_nodal_weights = at::einsum("ga,ge->ea", {shape_values.to(reference.device()), volume_weights});
        _instance_RGC_index = p_assembly.instance_RGC_index(_instance_name);
        const auto start = p_assembly.index_start(_instance_RGC_index);
        _pdU_indices = (3 * connectivity.unsqueeze(-1) + at::arange(3, connectivity.options())).flatten();
        m_local_dofs = _pdU_indices - start;
        m_reference_positions = reference_positions.flatten();
    }

    std::vector<Tensor> BodyForce::_get_stiffness(at::TensorList, bool if_onlyforce) const
    {
        const auto _pdU_values = (m_nodal_weights.unsqueeze(-1) * _parameters).flatten();
        if (if_onlyforce)
            return {_pdU_indices, _pdU_values};
        return {_pdU_indices, _pdU_values, _indices_matrix, _pdU_values.new_empty({0})};
    }

    Tensor BodyForce::_get_potential_energy(at::TensorList RGC) const
    {
        const auto U = m_reference_positions + RGC.at(_instance_RGC_index).flatten().index_select(0, m_local_dofs);
        const auto _pdU_values = (m_nodal_weights.unsqueeze(-1) * _parameters).flatten();
        return _pdU_values.dot(U);
    }
} // namespace torchfea
