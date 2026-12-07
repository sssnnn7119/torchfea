#include "model/loads/penalty_dof.h"
#include "model/assembly/analysis.h"
#include "model/part.h"

namespace torchfea
{
    PenaltyDoF::PenaltyDoF(std::string p_instance, int64_t p_dof, Tensor p_parameters)
        : ContinuousLoad(LoadKind::penalty_dof, std::move(p_parameters)), m_instance(std::move(p_instance)), m_local_dof(p_dof)
    {
    }

    PenaltyDoF::PenaltyDoF(int p_reference, int64_t p_dof, Tensor p_parameters)
        : ContinuousLoad(LoadKind::penalty_dof, std::move(p_parameters)), m_reference(p_reference), m_local_dof(p_dof)
    {
    }

    int64_t PenaltyDoF::target_dof(const Part &p_part) const
    {
        TORCH_CHECK_INDEX(m_local_dof >= 0, "Penalty DOF must be nonnegative");
        if (m_reference >= 0)
        {
            TORCH_CHECK_INDEX(m_local_dof < 6, "Penalty DOF is outside reference point coordinates");
            return 3 * static_cast<int64_t>(p_part.m_nodes.size()) + 6LL * m_reference + m_local_dof;
        }
        if (p_part.m_instance_order.empty())
        {
            TORCH_CHECK_VALUE(m_instance == p_part.m_name, "Unknown penalty instance ", m_instance);
            TORCH_CHECK_INDEX(m_local_dof < 3 * static_cast<int64_t>(p_part.m_nodes.size()),
                              "Penalty DOF is outside instance coordinates");
            return m_local_dof;
        }
        int64_t offset = 0;
        for (const auto &instance : p_part.m_instance_order)
        {
            const auto count = 3 * static_cast<int64_t>(p_part.m_instance_sizes.at(instance));
            if (instance == m_instance)
            {
                TORCH_CHECK_INDEX(m_local_dof < count, "Penalty DOF is outside instance coordinates");
                return offset + m_local_dof;
            }
            offset += count;
        }
        TORCH_CHECK_VALUE(false, "Unknown penalty instance ", m_instance);
    }

    void PenaltyDoF::describe_target(Load &p_definition) const
    {
        p_definition.m_instance = m_instance;
        p_definition.m_reference = m_reference;
        p_definition.m_local_dof = m_local_dof;
    }

    void PenaltyDoF::validate_target(const Part &p_part, size_t p_reference_count) const
    {
        if (m_reference >= 0)
            TORCH_CHECK_INDEX(static_cast<size_t>(m_reference) < p_reference_count, "Unknown reference point");
        target_dof(p_part);
    }

    void PenaltyDoF::mark_dofs(const Part &p_part, std::vector<bool> &p_active) const
    {
        p_active.at(target_dof(p_part)) = true;
    }

    void PenaltyDoF::initialize(const AssemblyAnalysis &p_assembly)
    {
        const auto &part = p_assembly.part();
        const auto &reference = p_assembly.reference_nodes();
        m_index = at::tensor({target_dof(part)}, at::kLong).to(reference.device());
    }

    EquilibriumContribution PenaltyDoF::assemble_rgc(const Tensor &p_rgc, bool p_tangent) const
    {
        const auto stiffness = parameters().narrow(0, 0, 1);
        const auto difference = p_rgc.index_select(0, m_index) - parameters()[1];
        EquilibriumContribution contribution{{m_index, stiffness * difference}, {}};
        if (p_tangent)
            contribution.m_tangent = {m_index, m_index, stiffness};
        return contribution;
    }

    Tensor PenaltyDoF::potential_energy(const Tensor &p_rgc) const
    {
        const auto difference = p_rgc.index_select(0, m_index) - parameters()[1];
        return 0.5 * parameters()[0] * difference.square().sum();
    }
} // namespace torchfea
