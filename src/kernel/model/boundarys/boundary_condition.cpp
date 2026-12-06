#include "model/boundarys/boundary_condition.h"
#include "model/instance.h"
#include "utils/tensor.h"
#include <torch/library.h>
#include <stdexcept>

namespace torchfea
{
    void BoundaryCondition::apply(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                                  FixedComponents &p_fixed) const
    {
        const auto key = p_instance.m_part->table_name(p_boundary.m_instance, p_boundary.m_node_set);
        for (int node : p_instance.require_node_set(key))
            p_fixed.m_nodes[node] |= p_boundary.m_axes;
    }

    void BoundaryCondition::validate_target(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                                            size_t) const
    {
        if (!p_instance.m_part ||
            !p_instance.node_set(p_instance.m_part->table_name(p_boundary.m_instance, p_boundary.m_node_set)))
            throw std::invalid_argument("Unknown instance or node set: " + p_boundary.m_instance + "/" +
                                        p_boundary.m_node_set);
    }

    int BoundaryCondition::component_mask() const
    {
        return 7;
    }

        /// Projects the selected Cartesian node or reference-point components onto zero displacement.
        Tensor project_components(const Tensor &p_field, const std::optional<Tensor> &p_nodes,
                                  at::IntArrayRef p_axes)
        {
            if (p_axes.empty())
                return p_field;
            const auto axes = at::tensor(p_axes, p_field.options().dtype(at::kLong));
            auto result = p_field.clone();
            if (p_nodes)
                result.index_put_({p_nodes->to(axes).flatten().unsqueeze(1), axes}, 0);
            else
                result.index_put_({axes}, 0);
            return result;
        }

        /// Updates an existing CPU DoF mask, including writable NumPy views supplied by a caller.
        void mark_components(Tensor p_mask, const std::optional<Tensor> &p_rows,
                             const std::optional<std::vector<int64_t>> &p_axes, bool p_enabled)
        {
            const auto options = p_mask.options().dtype(at::kLong);
            if (p_rows && p_axes)
                p_mask.index_put_({p_rows->to(options).flatten().unsqueeze(1), at::tensor(*p_axes, options)}, p_enabled);
            else if (p_rows)
                p_mask.index_put_({p_rows->to(options).flatten()}, p_enabled);
            else if (p_axes)
                p_mask.index_put_({at::tensor(*p_axes, options)}, p_enabled);
            else
                p_mask.fill_(p_enabled);
        }
    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("mark_components(Tensor(a!) mask, Tensor? rows, int[]? axes, bool enabled) -> ()", &mark_components);
    }

    void BoundaryConditionRp::apply(const BoundaryDefinition &p_boundary, const Instance &,
                                    FixedComponents &p_fixed) const
    {
        p_fixed.m_reference_points.at(p_boundary.m_reference) |= p_boundary.m_axes;
    }

    void BoundaryConditionRp::validate_target(const BoundaryDefinition &p_boundary, const Instance &,
                                              size_t p_reference_count) const
    {
        if (static_cast<size_t>(p_boundary.m_reference) >= p_reference_count)
            throw std::invalid_argument("Unknown boundary reference point");
    }

    int BoundaryConditionRp::component_mask() const
    {
        return 63;
    }

    void BaseBoundary::validate(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                                size_t p_reference_count) const
    {
        validate_target(p_boundary, p_instance, p_reference_count);
        if (p_boundary.m_axes < 0 || p_boundary.m_axes > component_mask())
            throw std::invalid_argument("Invalid constrained components");
    }

    const BaseBoundary &boundary_model(const BoundaryDefinition &p_boundary)
    {
        static const BoundaryCondition nodal;
        static const BoundaryConditionRp reference_point;
        if (p_boundary.m_reference < 0)
            return nodal;
        return reference_point;
    }

    FixedComponents fixed_components(const Instance &p_instance,
                                     const std::vector<BoundaryDefinition> &p_boundaries,
                                     size_t p_reference_count)
    {
        FixedComponents masks{std::vector<int>(p_instance.m_part->m_nodes.size()),
                              std::vector<int>(p_reference_count)};
        for (const auto &boundary : p_boundaries)
            boundary_model(boundary).apply(boundary, p_instance, masks);
        return masks;
    }
} // namespace torchfea
