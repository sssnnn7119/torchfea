#include "model/assembly/reduced_coordinates.h"
#include "utils/rotation.h"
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
    ReducedCoordinates::ReducedCoordinates(const Assembly &p_model) : m_assembly(p_model)
    {
        const auto &instance = p_model.m_instance;
        auto count = instance.m_part->m_nodes.size();
        m_fixed = fixed_components(instance, p_model.m_boundaries);
        const size_t references = p_model.m_reference_points.size();
        if (references > (INT32_MAX - 3 * count) / 6)
            throw std::length_error("Reduced coordinate count exceeds 32-bit indexing");
        m_owner = coupled_node_owners(instance, p_model.m_constraints, references);
        m_dof.assign(3 * count + 6 * references, -1);
        std::vector<int> rp_fixed(references);
        for (const auto &bc : p_model.m_boundaries)
            if (bc.m_reference >= 0)
                rp_fixed.at(bc.m_reference) |= bc.m_axes;
        std::vector<int> used(references);
        for (const auto &load : p_model.m_loads)
            if (load.m_kind == LoadKind::concentrated_force || load.m_kind == LoadKind::moment)
                used.at(load.m_reference) |= load.m_kind == LoadKind::moment ? 56 : 7;
        const auto activate = [&](size_t full) {
            m_dof[full] = static_cast<int>(m_active.size());
            m_active.push_back(full);
        };
        std::vector<bool> used_nodes(count, false);
        const auto activate_nodes = [&](const auto &p_indices) {
            for (int node : p_indices)
                used_nodes[node] = true;
        };
        const auto &part = *instance.m_part;
        for (const auto &[name, indices] : part.m_cells)
            if (p_model.block_enabled(name))
                activate_nodes(indices);
        for (const auto &load : p_model.m_loads)
        {
            if (load.m_kind == LoadKind::pressure)
                for (const auto &[width, faces] : part.m_surface_cells.at(part.table_name(load.m_instance, load.m_set)))
                    activate_nodes(faces);
            if (load.m_kind == LoadKind::body_force)
                activate_nodes(part.m_cells.at(part.table_name(load.m_instance, load.m_set)));
        }
        for (size_t node = 0; node < count; ++node)
        {
            if (m_owner[node] >= 0)
                used[m_owner[node]] = 63;
            else if (used_nodes[node])
                for (int axis = 0; axis < 3; ++axis)
                    if (!(m_fixed[node] & (1 << axis)))
                        activate(3 * node + axis);
        }
        for (size_t rp = 0; rp < references; ++rp)
            if (used[rp])
                for (int axis = 0; axis < 6; ++axis)
                    if ((used[rp] & (1 << axis)) && !(rp_fixed[rp] & (1 << axis)))
                        activate(3 * count + 6 * rp + axis);
        int64_t offset = 0;
        for (const auto &load : p_model.m_loads)
        {
            if (load.m_kind == LoadKind::concentrated_force || load.m_kind == LoadKind::moment)
            {
                const size_t start =
                    3 * count + 6 * load.m_reference + (load.m_kind == LoadKind::moment ? 3 : 0);
                for (int axis = 0; axis < 3; ++axis)
                    if (m_dof[start + axis] >= 0)
                    {
                        m_reference_rows.push_back(m_dof[start + axis]);
                        m_reference_load_columns.push_back(offset + axis);
                    }
            }
            offset += load.m_parameters.size();
        }
    }
    Tensor ReducedCoordinates::reference_load_residual(const Tensor &p_loads) const
    {
        auto residual = p_loads.new_zeros({size()});
        if (m_reference_rows.empty())
            return residual;
        return residual.index_add(0, at::tensor(m_reference_rows, at::kLong),
                                  -p_loads.index_select(0, at::tensor(m_reference_load_columns, at::kLong)));
    }
    int ReducedCoordinates::size() const
    {
        return static_cast<int>(m_active.size());
    }
    Kinematics ReducedCoordinates::evaluate(const Vector &p_gc, bool p_derivatives) const
    {
        if (p_gc.size() != size())
            throw std::invalid_argument("Invalid reduced coordinate count");
        Vector full = Vector::Zero(m_dof.size());
        for (int i = 0; i < size(); ++i)
            full[m_active[i]] = p_gc[i];
        Kinematics kinematics;
        const auto &reference = m_assembly.m_instance.m_part->m_nodes;
        auto positions = reference;
        std::vector<Triplet> entries;
        entries.reserve(reference.size() * 3);
        std::vector<Mat> rotations;
        std::vector<std::array<Mat, 3>> first;
        for (size_t reference_index = 0; reference_index < m_assembly.m_reference_points.size();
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
                rp >= 0 ? (position - vector3(m_assembly.m_reference_points[rp].m_location)).eval()
                        : Eigen::Vector3d::Zero().eval();
            const Eigen::Vector3d displacement =
                rp >= 0 ? (full.segment<3>(start) + rotations[rp] * offset - offset).eval()
                        : full.segment<3>(start).eval();
            for (int axis = 0; axis < 3; ++axis)
            {
                if (m_fixed[node_index] & (1 << axis))
                    continue;
                positions[node_index][axis] += displacement[axis];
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
        if (p_derivatives)
        {
            kinematics.m_jacobian.resize(3 * positions.size(), size());
            kinematics.m_jacobian.setFromTriplets(entries.begin(), entries.end());
        }
        return kinematics;
    }
    Tensor ReducedCoordinates::expanded(const Tensor &p_gc) const
    {
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == size(), "Invalid reduced coordinate count");
        return at::zeros({static_cast<int64_t>(m_dof.size())}, p_gc.options())
            .index_copy(0, at::tensor(m_active, at::kLong), p_gc);
    }

    std::vector<Tensor> ReducedCoordinates::redundant(const Tensor &p_gc, const Tensor &p_reference) const
    {
        auto full = expanded(p_gc);
        const int64_t nodes = m_owner.size();
        auto displacement = full.narrow(0, 0, 3 * nodes).view({nodes, 3});
        std::vector<Tensor> fields{displacement};
        std::vector<std::vector<int64_t>> coupled(m_assembly.m_reference_points.size());
        std::vector<int64_t> fixed;
        for (int64_t node = 0; node < nodes; ++node)
            if (m_owner[node] >= 0)
            {
                coupled[m_owner[node]].push_back(node);
                for (int axis = 0; axis < 3; ++axis)
                    if (m_fixed[node] & (1 << axis))
                        fixed.push_back(3 * node + axis);
            }
        for (size_t rp = 0; rp < coupled.size(); ++rp)
        {
            auto motion = full.narrow(0, 3 * nodes + 6 * rp, 6);
            fields.push_back(motion);
            if (coupled[rp].empty())
                continue;
            const auto indices = at::tensor(coupled[rp], at::kLong);
            const auto center =
                at::tensor(at::ArrayRef<double>(m_assembly.m_reference_points[rp].m_location), at::kDouble);
            const auto offset = p_reference.index_select(0, indices) - center;
            const auto moved =
                motion.narrow(0, 0, 3) + offset.matmul(rotation(motion.narrow(0, 3, 3)).t()) - offset;
            displacement = displacement.index_copy(0, indices, moved);
        }
        if (!fixed.empty())
            displacement =
                displacement.flatten().index_fill(0, at::tensor(fixed, at::kLong), 0).view({nodes, 3});
        fields[0] = displacement;
        return fields;
    }

    Tensor ReducedCoordinates::displacement(const Tensor &p_gc, const Tensor &p_reference) const
    {
        return redundant(p_gc, p_reference).front();
    }

    Tensor ReducedCoordinates::reduced(at::TensorList p_fields) const
    {
        TORCH_CHECK_VALUE(p_fields.size() == 1 + m_assembly.m_reference_points.size(),
                          "Invalid RGC field count");
        std::vector<Tensor> flat;
        for (size_t i = 0; i < p_fields.size(); ++i)
        {
            TORCH_CHECK_VALUE(p_fields[i].numel() == (i == 0 ? 3 * m_owner.size() : 6),
                              "Invalid RGC field size");
            flat.push_back(p_fields[i].reshape({-1}));
        }
        return at::cat(flat).index_select(0, at::tensor(m_active, at::kLong));
    }

    Sparse ReducedCoordinates::curvature(const Kinematics &p_kinematics, const Vector &p_force) const
    {
        std::vector<Triplet> entries;
        for (size_t node_index = 0; node_index < m_owner.size(); ++node_index)
        {
            int reference_index = m_owner[node_index];
            if (reference_index < 0)
            {
                continue;
            }
            Eigen::Vector3d offset = vector3(m_assembly.m_instance.m_part->m_nodes[node_index]) -
                                     vector3(m_assembly.m_reference_points[reference_index].m_location);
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
