#include "model/assembly/reduced_coordinates.h"
#include "utils/rotation.h"
#include "model/loads/base.h"
#include <torch/csrc/autograd/autograd.h>
namespace torchfea
{
    namespace
    {
        /// Converts one point to a Cartesian Eigen vector.
        /// @param[in] p_point Three coordinates in model units.
        /// @return Cartesian vector.
        Eigen::Vector3d vector3(const Point &p_point)
        {
            return {p_point[0], p_point[1], p_point[2]};
        }
        using Mat = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
    } // namespace
    ReducedCoordinates::ReducedCoordinates(const Instance &p_instance,
                                           const std::vector<ReferencePoint> &p_references)
        : m_part(p_instance.m_part), m_reference_points(p_references)
    {
        if (!m_part)
            throw std::invalid_argument("The assembly has no placed mesh");
        const size_t references = m_reference_points.size();
        const auto node_dofs = p_instance.redundant_dof_count();
        const size_t reference_dofs = references ? m_reference_points.front().redundant_dof_count() : 0;
        if (node_dofs > INT32_MAX || (references && references > (INT32_MAX - node_dofs) / reference_dofs))
            throw std::length_error("Reduced coordinate count exceeds 32-bit indexing");
        m_dof.assign(node_dofs + reference_dofs * references, -1);
    }

    ReducedCoordinates::ReducedCoordinates(const AssemblySnapshot &p_model)
        : ReducedCoordinates(p_model.m_instance, p_model.m_reference_points)
    {
        define_required_dofs(p_model);
    }

    void ReducedCoordinates::define_required_dofs(const AssemblySnapshot &p_assembly)
    {
        const auto &instance = p_assembly.m_instance;
        const auto count = m_part->m_nodes.size();
        const auto references = m_reference_points.size();
        auto fixed = fixed_components(instance, p_assembly.m_boundaries, references);
        m_fixed = std::move(fixed.m_nodes);
        m_owner = coupled_node_owners(instance, p_assembly.m_constraints, references);
        const auto &rp_fixed = fixed.m_reference_points;
        const auto activate = [&](size_t p_full) {
            m_dof[p_full] = static_cast<int>(m_rgc_remain.size());
            m_rgc_remain.push_back(p_full);
        };
        std::vector<bool> active(m_dof.size(), false);
        const auto activate_nodes = [&](const auto &p_indices) {
            for (int node : p_indices)
                std::fill_n(active.begin() + 3 * node, 3, true);
        };
        const auto &part = *m_part;
        for (const auto &[name, indices] : part.m_cells)
            if (p_assembly.block_enabled(name))
                activate_nodes(indices);
        for (const auto &load : p_assembly.m_loads)
            load.object().mark_dofs(part, active);
        std::vector<std::vector<int64_t>> coupled(references);
        std::vector<int64_t> fixed_coupled_dofs;
        for (size_t node = 0; node < count; ++node)
        {
            if (m_owner[node] >= 0)
            {
                std::fill_n(active.begin() + 3 * count + 6 * m_owner[node], 6, true);
                coupled[m_owner[node]].push_back(node);
                for (int axis = 0; axis < 3; ++axis)
                    if (m_fixed[node] & (1 << axis))
                        fixed_coupled_dofs.push_back(3 * node + axis);
            }
            else
                for (int axis = 0; axis < 3; ++axis)
                    if (active[3 * node + axis] && !(m_fixed[node] & (1 << axis)))
                        activate(3 * node + axis);
        }
        for (size_t rp = 0; rp < references; ++rp)
        {
            for (int axis = 0; axis < 6; ++axis)
                if (active[3 * count + 6 * rp + axis] && !(rp_fixed[rp] & (1 << axis)))
                    activate(3 * count + 6 * rp + axis);
            m_coupled_nodes.push_back(at::tensor(coupled[rp], at::kLong));
            m_centers.push_back(at::tensor(at::ArrayRef<double>(m_reference_points[rp].m_location), at::kDouble));
        }
        m_rgc_remain_index = at::tensor(m_rgc_remain, at::kLong);
        m_fixed_coupled_dofs = at::tensor(fixed_coupled_dofs, at::kLong);
    }
    int ReducedCoordinates::size() const
    {
        return static_cast<int>(m_rgc_remain.size());
    }
    Kinematics ReducedCoordinates::evaluate(const Vector &p_gc, bool p_derivatives) const
    {
        if (p_gc.size() != size())
            throw std::invalid_argument("Invalid reduced coordinate count");
        Vector full = Vector::Zero(m_dof.size());
        for (int i = 0; i < size(); ++i)
            full[m_rgc_remain[i]] = p_gc[i];
        Kinematics kinematics;
        const auto &reference = m_part->m_nodes;
        auto positions = reference;
        std::vector<Triplet> entries;
        entries.reserve(reference.size() * 3);
        std::vector<Mat> rotations;
        std::vector<std::array<Mat, 3>> first;
        for (size_t reference_index = 0; reference_index < m_reference_points.size();
             ++reference_index)
        {
            int start = 3 * reference.size() + 6 * reference_index + 3;
            auto rotation_vector = at::tensor({full[start], full[start + 1], full[start + 2]}, at::kDouble);
            if (!p_derivatives)
            {
                const auto matrix = rotation(rotation_vector).contiguous();
                rotations.emplace_back(Eigen::Map<const Mat>(matrix.const_data_ptr<double>()));
                continue;
            }
            const auto [matrix, jacobian, hessian] = rotation_derivatives(rotation_vector);
            const auto values = matrix.contiguous();
            rotations.emplace_back(Eigen::Map<const Mat>(values.const_data_ptr<double>()));
            first.emplace_back();
            kinematics.m_rotation_hessians.emplace_back();
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto derivative = jacobian.select(2, axis).contiguous();
                first.back()[axis] = Eigen::Map<const Mat>(derivative.const_data_ptr<double>());
                for (int component = 0; component < 3; ++component)
                {
                    const auto derivative2 = hessian.select(2, axis).select(2, component).contiguous();
                    kinematics.m_rotation_hessians.back()[3 * axis + component] =
                        Eigen::Map<const Mat>(derivative2.const_data_ptr<double>());
                }
            }
        }
        for (size_t node_index = 0; node_index < positions.size(); ++node_index)
        {
            auto position = vector3(positions[node_index]);
            const int rp = m_owner[node_index];
            const size_t start = rp >= 0 ? 3 * reference.size() + 6 * rp : 3 * node_index;
            const auto offset =
                rp >= 0 ? (position - vector3(m_reference_points[rp].m_location)).eval()
                        : Eigen::Vector3d::Zero().eval();
            const Eigen::Vector3d displacement =
                rp >= 0 ? (full.segment<3>(start) + rotations[rp] * offset - offset).eval()
                        : full.segment<3>(start).eval();
            for (int axis = 0; axis < 3; ++axis)
            {
                if (m_fixed[node_index] & (1 << axis))
                    continue;
                positions[node_index][axis] += displacement[axis];
                full[3 * node_index + axis] = displacement[axis];
                if (!p_derivatives)
                    continue;
                if (m_dof[start + axis] >= 0)
                    entries.emplace_back(3 * node_index + axis, m_dof[start + axis], 1.);
                if (rp >= 0)
                    for (int rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
                    {
                        const auto column = m_dof[start + 3 + rotation_axis];
                        if (column >= 0)
                            entries.emplace_back(3 * node_index + axis, column,
                                                 first[rp][rotation_axis].row(axis).dot(offset));
                    }
            }
        }
        kinematics.m_position = points(positions);
        kinematics.m_rgc = at::tensor(at::ArrayRef<double>(full.data(), full.size()), at::kDouble);
        if (p_derivatives)
        {
            for (size_t reference_dof = 3 * positions.size(); reference_dof < m_dof.size(); ++reference_dof)
                if (m_dof[reference_dof] >= 0)
                    entries.emplace_back(reference_dof, m_dof[reference_dof], 1.);
            kinematics.m_jacobian.resize(m_dof.size(), size());
            kinematics.m_jacobian.setFromTriplets(entries.begin(), entries.end());
        }
        return kinematics;
    }
    Tensor ReducedCoordinates::expanded(const Tensor &p_gc) const
    {
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == size(), "Invalid reduced coordinate count");
        return at::zeros({static_cast<int64_t>(m_dof.size())}, p_gc.options())
            .index_copy(0, m_rgc_remain_index, p_gc);
    }

    Tensor ReducedCoordinates::redundant_vector(const Tensor &p_gc, const Tensor &p_reference) const
    {
        auto full = expanded(p_gc);
        const int64_t nodes = m_owner.size();
        auto displacement = full.narrow(0, 0, 3 * nodes).view({nodes, 3});
        for (size_t rp = 0; rp < m_coupled_nodes.size(); ++rp)
        {
            const auto motion = full.narrow(0, 3 * nodes + 6 * rp, 6);
            const auto &indices = m_coupled_nodes[rp];
            if (!indices.numel())
                continue;
            const auto offset = p_reference.index_select(0, indices) - m_centers[rp];
            const auto moved =
                motion.narrow(0, 0, 3) + offset.matmul(rotation(motion.narrow(0, 3, 3)).t()) - offset;
            displacement = displacement.index_copy(0, indices, moved);
        }
        if (m_fixed_coupled_dofs.numel())
            displacement = displacement.flatten().index_fill(0, m_fixed_coupled_dofs, 0).view({nodes, 3});
        return at::cat({displacement.flatten(), full.slice(0, 3 * nodes)});
    }

    std::vector<Tensor> ReducedCoordinates::redundant(const Tensor &p_gc, const Tensor &p_reference) const
    {
        const auto rgc = redundant_vector(p_gc, p_reference);
        const int64_t nodal_dofs = 3 * m_owner.size();
        std::vector<Tensor> fields{rgc.narrow(0, 0, nodal_dofs).view({-1, 3})};
        for (size_t reference = 0; reference < m_reference_points.size(); ++reference)
            fields.push_back(rgc.narrow(0, nodal_dofs + 6 * reference, 6));
        return fields;
    }

    Tensor ReducedCoordinates::displacement(const Tensor &p_gc, const Tensor &p_reference) const
    {
        return redundant_vector(p_gc, p_reference).narrow(0, 0, 3 * m_owner.size()).view({-1, 3});
    }

    Tensor ReducedCoordinates::reduced(at::TensorList p_fields) const
    {
        TORCH_CHECK_VALUE(p_fields.size() == 1 + m_reference_points.size(),
                          "Invalid RGC field count");
        std::vector<Tensor> flat;
        for (size_t i = 0; i < p_fields.size(); ++i)
        {
            TORCH_CHECK_VALUE(p_fields[i].numel() == (i == 0 ? 3 * m_owner.size() : 6),
                              "Invalid RGC field size");
            flat.push_back(p_fields[i].reshape({-1}));
        }
        return at::cat(flat).index_select(0, m_rgc_remain_index);
    }

    Sparse ReducedCoordinates::curvature(const Kinematics &p_kinematics, Eigen::Ref<const Vector> p_force) const
    {
        std::vector<Triplet> entries;
        for (size_t node_index = 0; node_index < m_owner.size(); ++node_index)
        {
            int reference_index = m_owner[node_index];
            if (reference_index < 0)
            {
                continue;
            }
            Eigen::Vector3d offset = vector3(m_part->m_nodes[node_index]) -
                                     vector3(m_reference_points[reference_index].m_location);
            int start = 3 * m_owner.size() + 6 * reference_index + 3;
            Eigen::Vector3d force = p_force.segment<3>(3 * node_index);
            for (int axis = 0; axis < 3; ++axis)
                if (m_fixed[node_index] & (1 << axis))
                    force[axis] = 0;
            for (int rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
            {
                for (int component = 0; component < 3; ++component)
                {
                    if (m_dof[start + rotation_axis] < 0 || m_dof[start + component] < 0)
                        continue;
                    entries.emplace_back(
                        m_dof[start + rotation_axis], m_dof[start + component],
                        force.dot(
                            p_kinematics.m_rotation_hessians[reference_index][3 * rotation_axis + component] *
                            offset));
                }
            }
        }
        Sparse result(size(), size());
        result.setFromTriplets(entries.begin(), entries.end());
        return result;
    }
} // namespace torchfea
