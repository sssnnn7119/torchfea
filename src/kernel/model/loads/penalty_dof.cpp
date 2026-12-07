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
        TORCH_CHECK_INDEX(m_local_dof >= 0, "Penalty DOF must be nonnegative");
        if (m_reference >= 0)
        {
            TORCH_CHECK_INDEX(m_local_dof < 6, "Penalty DOF is outside reference point coordinates");
            return 3 * static_cast<int64_t>(p_part.m_nodes.size()) + 6LL * m_reference + m_local_dof;
        }
        if (p_part.m_instance_order.empty())
        {
            TORCH_CHECK_VALUE(m_instance_name == p_part.m_name, "Unknown penalty instance ", m_instance_name);
            TORCH_CHECK_INDEX(m_local_dof < 3 * static_cast<int64_t>(p_part.m_nodes.size()),
                              "Penalty DOF is outside instance coordinates");
            return m_local_dof;
        }
        int64_t offset = 0;
        for (const auto &instance : p_part.m_instance_order)
        {
            const auto count = 3 * static_cast<int64_t>(p_part.m_instance_sizes.at(instance));
            if (instance == m_instance_name)
            {
                TORCH_CHECK_INDEX(m_local_dof < count, "Penalty DOF is outside instance coordinates");
                return offset + m_local_dof;
            }
            offset += count;
        }
        TORCH_CHECK_VALUE(false, "Unknown penalty instance ", m_instance_name);
    }

    std::map<std::string, c10::IValue> Penalty_DoF::_serialize() const
    {
        auto fields = BaseLoad::_serialize();
        fields.emplace("obj_name", m_instance_name);
        fields.emplace("s", m_local_dof);
        fields.emplace("reference_index", m_reference);
        return fields;
    }

    void Penalty_DoF::validate_target(const PlacedMesh &p_part, size_t p_reference_count) const
    {
        if (m_reference >= 0)
            TORCH_CHECK_INDEX(static_cast<size_t>(m_reference) < p_reference_count, "Unknown reference point");
        target_dof(p_part);
    }

    void Penalty_DoF::mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const
    {
        p_active.at(target_dof(p_part)) = true;
    }

    void Penalty_DoF::initialize(const AssemblyAnalysis &p_assembly)
    {
        const auto &part = p_assembly.placed_mesh();
        const auto &reference = p_assembly.reference_nodes();
        _rgc_list_index = m_reference >= 0 ? p_assembly.reference_point_RGC_index(m_reference)
                                          : p_assembly.instance_RGC_index(m_instance_name);
        _indices_force = at::tensor({target_dof(part)}, at::kLong).to(reference.device());
    }

    Tensor Penalty_DoF::_get_s_now(at::TensorList RGC) const
    {
        return RGC.at(_rgc_list_index).flatten().narrow(0, m_local_dof, 1);
    }

    std::vector<Tensor> Penalty_DoF::_get_stiffness(at::TensorList RGC, bool if_onlyforce) const
    {
        const auto k = _parameters.narrow(0, 0, 1);
        const auto F_values = k * (_parameters[1] - _get_s_now(RGC));
        if (if_onlyforce)
            return {_indices_force, F_values};
        return {_indices_force, F_values, at::stack({_indices_force, _indices_force}), -k};
    }

    Tensor Penalty_DoF::_get_potential_energy(at::TensorList RGC) const
    {
        const auto difference = _get_s_now(RGC) - _parameters[1];
        return -0.5 * _parameters[0] * difference.square().sum();
    }
} // namespace torchfea
