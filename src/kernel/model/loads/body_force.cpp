#include "model/loads/body_force.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include "model/elements/reference_cell.h"
#include "model/part.h"
#include <algorithm>

namespace torchfea
{
    BodyForce::BodyForce(std::string p_instance_name, std::string p_element_name, Tensor p_force_density)
        : ContinuousLoad(std::move(p_force_density)), m_instance_name(std::move(p_instance_name)),
          m_element_name(std::move(p_element_name))
    {
    }

    Serializable::Fields BodyForce::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("_instance_name", this->m_instance_name);
        fields.emplace("_element_name", this->m_element_name);
        return fields;
    }

    void BodyForce::validate_target(const PlacedMesh &p_part, size_t) const
    {
        if (!p_part.m_cells.contains(p_part.table_name(this->m_instance_name, this->m_element_name)))
            throw std::invalid_argument("Unknown load target " + this->m_element_name);
    }

    void BodyForce::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        for (const int node : p_part.m_cells.at(p_part.table_name(this->m_instance_name, this->m_element_name)))
            std::fill_n(p_active.begin() + 3 * node, 3, true);
    }

    void BodyForce::initialize(const Assembly &p_assembly)
    {
        const auto &part = p_assembly.placed_mesh();
        const auto &reference = p_assembly.reference_nodes();
        const auto block_key = part.table_name(this->m_instance_name, this->m_element_name);
        const auto &cell = reference_cell(part.block_type(block_key));
        const auto [shape_values, shape_gradients] = cell.shape_functions();
        const auto connectivity = at::tensor(part.m_cells.at(block_key), at::kLong)
                                      .view({-1, shape_values.size(1)})
                                      .to(reference.device());
        const auto reference_positions = reference.index({connectivity});
        const auto volume_weights =
            shape_gradients.to(reference.device()).unsqueeze(1).matmul(reference_positions).det() *
            at::tensor(cell.m_weights, at::kDouble).to(reference.device()).unsqueeze(1);
        this->m_nodal_weights = at::einsum("ga,ge->ea", {shape_values.to(reference.device()), volume_weights});
        this->m_instance_RGC_index = p_assembly.instance_RGC_index(this->m_instance_name);
        const auto start = p_assembly.index_start(this->m_instance_RGC_index);
        this->m_pdU_indices = (3 * connectivity.unsqueeze(-1) + at::arange(3, connectivity.options())).flatten();
        this->m_local_dofs = this->m_pdU_indices - start;
        this->m_reference_positions = reference_positions.flatten();
    }

    std::vector<Tensor> BodyForce::_get_stiffness(at::TensorList, bool p_if_onlyforce) const
    {
        const auto _pdU_values = (this->m_nodal_weights.unsqueeze(-1) * this->m_parameters).flatten();
        if (p_if_onlyforce)
            return {this->m_pdU_indices, _pdU_values};
        return {this->m_pdU_indices, _pdU_values, this->m_indices_matrix, _pdU_values.new_empty({0})};
    }

    Tensor BodyForce::_get_potential_energy(at::TensorList p_RGC) const
    {
        const auto U = this->m_reference_positions + p_RGC.at(this->m_instance_RGC_index).flatten().index_select(0, this->m_local_dofs);
        const auto _pdU_values = (this->m_nodal_weights.unsqueeze(-1) * this->m_parameters).flatten();
        return _pdU_values.dot(U);
    }
} // namespace torchfea
