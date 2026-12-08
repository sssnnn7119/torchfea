#include "model/loads/penalty_dof.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include "model/part.h"

namespace torchfea
{
    Penalty_DoF::Penalty_DoF(std::string p_instance_name, int64_t p_dof, Tensor p_parameters)
        : ContinuousLoad(std::move(p_parameters)), m_instance_name(std::move(p_instance_name)), m_local_dof(p_dof)
    {
    }

    Penalty_DoF::Penalty_DoF(int p_reference, int64_t p_dof, Tensor p_parameters)
        : ContinuousLoad(std::move(p_parameters)), m_reference(p_reference), m_local_dof(p_dof)
    {
    }

    int64_t Penalty_DoF::target_dof(const PlacedMesh &p_part) const
    {
        TORCH_CHECK_INDEX(this->m_local_dof >= 0, "Penalty DOF must be nonnegative");
        if (this->m_reference >= 0)
        {
            TORCH_CHECK_INDEX(this->m_local_dof < 6, "Penalty DOF is outside reference point coordinates");
            return 3 * static_cast<int64_t>(p_part.m_nodes.size()) + 6LL * this->m_reference + this->m_local_dof;
        }
        if (p_part.m_instance_order.empty())
        {
            TORCH_CHECK_VALUE(this->m_instance_name == p_part.m_name, "Unknown penalty instance ", this->m_instance_name);
            TORCH_CHECK_INDEX(this->m_local_dof < 3 * static_cast<int64_t>(p_part.m_nodes.size()),
                              "Penalty DOF is outside instance coordinates");
            return this->m_local_dof;
        }
        int64_t offset = 0;
        for (const auto &instance : p_part.m_instance_order)
        {
            const auto count = 3 * static_cast<int64_t>(p_part.m_instance_sizes.at(instance));
            if (instance == this->m_instance_name)
            {
                TORCH_CHECK_INDEX(this->m_local_dof < count, "Penalty DOF is outside instance coordinates");
                return offset + this->m_local_dof;
            }
            offset += count;
        }
        TORCH_CHECK_VALUE(false, "Unknown penalty instance ", this->m_instance_name);
    }

    Serializable::Fields Penalty_DoF::_serialize() const
    {
        auto fields = this->BaseLoad::_serialize();
        fields.emplace("obj_name", this->m_instance_name);
        fields.emplace("s", this->m_local_dof);
        fields.emplace("reference_index", this->m_reference);
        return fields;
    }

    void Penalty_DoF::validate_target(const PlacedMesh &p_part, size_t p_reference_count) const
    {
        if (this->m_reference >= 0)
            TORCH_CHECK_INDEX(static_cast<size_t>(this->m_reference) < p_reference_count, "Unknown reference point");
        this->target_dof(p_part);
    }

    void Penalty_DoF::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        p_active.at(this->target_dof(p_part)) = true;
    }

    void Penalty_DoF::initialize(const Assembly &p_assembly)
    {
        const auto &part = p_assembly.placed_mesh();
        const auto &reference = p_assembly.reference_nodes();
        this->m_rgc_list_index = this->m_reference >= 0 ? p_assembly.reference_point_RGC_index(this->m_reference)
                                          : p_assembly.instance_RGC_index(this->m_instance_name);
        this->m_indices_force = at::tensor({this->target_dof(part)}, at::kLong).to(reference.device());
    }

    Tensor Penalty_DoF::_get_s_now(at::TensorList p_RGC) const
    {
        return p_RGC.at(this->m_rgc_list_index).flatten().narrow(0, this->m_local_dof, 1);
    }

    std::vector<Tensor> Penalty_DoF::_get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const
    {
        const auto k = this->m_parameters.narrow(0, 0, 1);
        const auto F_values = k * (this->m_parameters[1] - this->_get_s_now(p_RGC));
        if (p_if_onlyforce)
            return {this->m_indices_force, F_values};
        return {this->m_indices_force, F_values, at::stack({this->m_indices_force, this->m_indices_force}), -k};
    }

    Tensor Penalty_DoF::_get_potential_energy(at::TensorList p_RGC) const
    {
        const auto difference = this->_get_s_now(p_RGC) - this->m_parameters[1];
        return -0.5 * this->m_parameters[0] * difference.square().sum();
    }
} // namespace torchfea
