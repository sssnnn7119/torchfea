#include "model/loads/spring.h"
#include "model/assembly/analysis.h"
#include "model/part.h"

namespace torchfea
{
    Spring::Spring(int p_first, int p_second, Tensor p_parameters)
        : BaseLoad(LoadKind::spring_rp_rp, std::move(p_parameters)), m_first_reference(p_first), m_second_reference(p_second)
    {
        TORCH_CHECK_INDEX(p_second >= 0, "Missing second spring reference point");
    }

    Spring::Spring(int p_first, Tensor p_parameters)
        : BaseLoad(LoadKind::spring_rp_point, std::move(p_parameters)), m_first_reference(p_first)
    {
    }

    int64_t Spring::first_dof(const Part &p_part, int p_reference)
    {
        return 3 * static_cast<int64_t>(p_part.m_nodes.size()) + 6LL * p_reference;
    }

    void Spring::describe_target(Load &p_definition) const
    {
        p_definition.m_reference = m_first_reference;
        p_definition.m_second_reference = m_second_reference;
    }

    void Spring::validate_target(const Part &, size_t p_reference_count) const
    {
        const auto valid_reference = [p_reference_count](int p_index) {
            return p_index >= 0 && static_cast<size_t>(p_index) < p_reference_count;
        };
        TORCH_CHECK_INDEX(valid_reference(m_first_reference) &&
                              (m_second_reference < 0 || valid_reference(m_second_reference)),
                          "Unknown spring reference point");
    }

    void Spring::mark_dofs(const Part &p_part, std::vector<bool> &p_active) const
    {
        const auto first = first_dof(p_part, m_first_reference);
        for (int axis = 0; axis < 3; ++axis)
            p_active.at(first + axis) = true;
        if (m_second_reference >= 0)
        {
            const auto second = first_dof(p_part, m_second_reference);
            for (int axis = 0; axis < 3; ++axis)
                p_active.at(second + axis) = true;
        }
    }

    void Spring::initialize(const AssemblyAnalysis &p_assembly)
    {
        const auto &part = p_assembly.part();
        const auto &reference = p_assembly.reference_nodes();
        const auto reference_points = p_assembly.reference_points();
        const auto first = first_dof(part, m_first_reference);
        const auto index_options = reference.options().dtype(at::kLong);
        m_indices = at::arange(first, first + 3, index_options);
        const auto origin = at::tensor(at::ArrayRef<double>(reference_points[m_first_reference].m_location),
                                       at::kDouble).to(reference);
        if (m_second_reference < 0)
        {
            m_reference_segment = -origin;
            m_nominal_length = (parameters().narrow(0, 2, 3).to(origin) - origin).norm();
        }
        else
        {
            const auto second = first_dof(part, m_second_reference);
            m_indices = at::cat({m_indices, at::arange(second, second + 3, index_options)});
            const auto endpoint = at::tensor(
                at::ArrayRef<double>(reference_points[m_second_reference].m_location), at::kDouble).to(origin);
            m_reference_segment = endpoint - origin;
            m_nominal_length = m_reference_segment.norm();
        }
    }

    Tensor Spring::segment(const Tensor &p_rgc) const
    {
        const auto translation = p_rgc.index_select(0, m_indices);
        const auto endpoint = m_second_reference < 0 ? parameters().narrow(0, 2, 3) : translation.narrow(0, 3, 3);
        return m_reference_segment + endpoint - translation.narrow(0, 0, 3);
    }

    Tensor Spring::rest_length() const
    {
        const auto prescribed = parameters()[1];
        return at::where(prescribed < 0., m_nominal_length, prescribed);
    }

    EquilibriumContribution Spring::assemble_rgc(const Tensor &p_rgc, bool p_tangent) const
    {
        const auto current_segment = segment(p_rgc);
        const auto length = current_segment.norm();
        const auto extension = length - rest_length();
        const auto valid_length = length >= 1e-16;
        const auto safe_length = at::where(valid_length, length, at::ones_like(length));
        const auto direction = current_segment / safe_length;
        const auto axial_force = at::where(valid_length, parameters()[0] * extension * direction,
                                           at::zeros_like(direction));
        EquilibriumContribution contribution;
        contribution.m_residual = {m_indices, m_second_reference < 0 ? -axial_force : at::cat({-axial_force, axial_force})};
        if (!p_tangent)
            return contribution;

        const auto axial_projector = direction.outer(direction);
        const auto identity = at::eye(3, current_segment.options());
        const auto block = at::where(length >= 1e-12,
                                     parameters()[0] * (axial_projector + extension / safe_length *
                                                        (identity - axial_projector)),
                                     at::zeros_like(identity));
        const auto tangent = m_second_reference < 0 ? block : at::cat({at::cat({block, -block}, 1),
                                                               at::cat({-block, block}, 1)}, 0);
        const auto count = m_indices.numel();
        contribution.m_tangent = {m_indices.repeat_interleave(count), m_indices.repeat({count}), tangent.flatten()};
        return contribution;
    }

    Tensor Spring::potential_energy(const Tensor &p_rgc) const
    {
        const auto extension = segment(p_rgc).norm() - rest_length();
        return 0.5 * parameters()[0] * extension.square();
    }
} // namespace torchfea
