#include "model/loads/reference_point_load.h"
#include "model/assembly/analysis.h"
#include "model/part.h"

namespace torchfea
{
    ReferencePointLoad::ReferencePointLoad(LoadKind p_kind, int p_reference, int p_component, Tensor p_parameters)
        : ContinuousLoad(p_kind, std::move(p_parameters)), m_reference(p_reference), m_component(p_component)
    {
    }

    void ReferencePointLoad::describe_target(Load &p_definition) const
    {
        p_definition.m_reference = m_reference;
    }

    void ReferencePointLoad::validate_target(const Part &, size_t p_reference_count) const
    {
        if (m_reference < 0 || static_cast<size_t>(m_reference) >= p_reference_count)
            throw std::invalid_argument("Unknown load reference point");
    }

    int64_t ReferencePointLoad::first_dof(const Part &p_part) const
    {
        return 3 * static_cast<int64_t>(p_part.m_nodes.size()) + int64_t{6} * m_reference + m_component;
    }

    void ReferencePointLoad::mark_dofs(const Part &p_part, std::vector<bool> &p_active) const
    {
        const auto start = first_dof(p_part);
        for (int axis = 0; axis < 3; ++axis)
            p_active.at(start + axis) = true;
    }

    void ReferencePointLoad::initialize(const AssemblyAnalysis &p_assembly)
    {
        const auto &part = p_assembly.part();
        const auto &reference = p_assembly.reference_nodes();
        const auto start = first_dof(part);
        m_rgc_indices = at::arange(start, start + 3, reference.options().dtype(at::kLong));
    }

    EquilibriumContribution ReferencePointLoad::assemble_rgc(const Tensor &, bool) const
    {
        return {{m_rgc_indices, -parameters()}, {}};
    }

    Tensor ReferencePointLoad::potential_energy(const Tensor &p_rgc) const
    {
        return -p_rgc.index_select(0, m_rgc_indices).dot(parameters());
    }

    ConcentrateForce::ConcentrateForce(int p_reference, Tensor p_force)
        : ReferencePointLoad(LoadKind::concentrated_force, p_reference, 0, std::move(p_force))
    {
    }

    Moment::Moment(int p_reference, Tensor p_moment)
        : ReferencePointLoad(LoadKind::moment, p_reference, 3, std::move(p_moment))
    {
    }
} // namespace torchfea
