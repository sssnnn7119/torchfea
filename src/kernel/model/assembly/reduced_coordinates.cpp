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
        const auto fixed = fixed_nodes(instance, p_model.m_boundaries);
        m_owner = coupled_node_owners(instance, p_model.m_constraints, p_model.m_reference_points.size(), fixed);
        m_free_start.assign(count, -1);
        for (size_t node_index = 0; node_index < count; ++node_index)
        {
            if (!fixed[node_index] && m_owner[node_index] < 0)
            {
                m_free_start[node_index] = m_rp_start;
                m_rp_start += 3;
            }
        }
    }
    int ReducedCoordinates::size() const
    {
        if (m_assembly.m_reference_points.size() > static_cast<size_t>((INT32_MAX - m_rp_start) / 6))
        {
            throw std::length_error("Reduced coordinate count exceeds 32-bit indexing");
        }
        return m_rp_start + 6 * static_cast<int>(m_assembly.m_reference_points.size());
    }
    Kinematics ReducedCoordinates::evaluate(const Vector &p_generalized_coordinates,
                                            bool p_derivatives) const
    {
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
            int start = m_rp_start + 6 * reference_index + 3;
            auto rotation_vector =
                at::tensor({p_generalized_coordinates[start], p_generalized_coordinates[start + 1],
                            p_generalized_coordinates[start + 2]},
                           at::kDouble);
            rotation_vector.set_requires_grad(p_derivatives);
            const auto rotation_matrix = rotation(rotation_vector).contiguous();
            rotations.emplace_back();
            for (int row = 0; row < 3; ++row)
            {
                for (int column = 0; column < 3; ++column)
                {
                    rotations.back()(row, column) = rotation_matrix[row][column].item<double>();
                }
            }
            if (!p_derivatives)
            {
                continue;
            }
            first.emplace_back();
            kinematics.m_rotation_hessians.emplace_back();
            for (int row = 0; row < 3; ++row)
            {
                for (int column = 0; column < 3; ++column)
                {
                    const auto first_derivative = torch::autograd::grad(
                        {rotation_matrix[row][column]}, {rotation_vector}, {}, true, true)[0];
                    for (int rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
                    {
                        first[reference_index][rotation_axis](row, column) =
                            first_derivative[rotation_axis].item<double>();
                        const auto second_derivative = torch::autograd::grad(
                            {first_derivative[rotation_axis]}, {rotation_vector}, {}, true)[0];
                        for (int component = 0; component < 3; ++component)
                        {
                            kinematics
                                .m_rotation_hessians[reference_index][3 * rotation_axis + component](
                                    row, column) = second_derivative[component].item<double>();
                        }
                    }
                }
            }
        }
        for (size_t node_index = 0; node_index < positions.size(); ++node_index)
        {
            auto position = vector3(positions[node_index]);
            int start = m_free_start[node_index], reference_index = m_owner[node_index];
            if (reference_index >= 0)
            {
                start = m_rp_start + 6 * reference_index;
                const auto center = vector3(m_assembly.m_reference_points[reference_index].m_location);
                Eigen::Vector3d offset = position - center;
                position = center + p_generalized_coordinates.segment<3>(start) +
                           rotations[reference_index] * offset;
                if (p_derivatives)
                {
                    for (int rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
                    {
                        const Eigen::Vector3d displacement_derivative =
                            first[reference_index][rotation_axis] * offset;
                        for (int component = 0; component < 3; ++component)
                        {
                            entries.emplace_back(3 * node_index + component, start + 3 + rotation_axis,
                                                 displacement_derivative[component]);
                        }
                    }
                }
            }
            else if (start >= 0)
            {
                position += p_generalized_coordinates.segment<3>(start);
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                positions[node_index][axis] = position[axis];
            }
            if (p_derivatives && start >= 0)
            {
                for (int component = 0; component < 3; ++component)
                {
                    entries.emplace_back(3 * node_index + component, start + component, 1.);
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
    Tensor ReducedCoordinates::displacement(const Tensor &p_gc, const Tensor &p_reference) const
    {
        TORCH_CHECK(p_gc.numel() == size(), "Invalid reduced coordinate count");
        std::vector<int64_t> free_nodes;
        std::vector<std::vector<int64_t>> coupled(m_assembly.m_reference_points.size());
        for (size_t node = 0; node < m_owner.size(); ++node)
        {
            if (m_free_start[node] >= 0)
                free_nodes.push_back(node);
            else if (m_owner[node] >= 0)
                coupled[m_owner[node]].push_back(node);
        }
        auto displacement = at::zeros_like(p_reference);
        if (!free_nodes.empty())
        {
            displacement = displacement.index_copy(0, at::tensor(free_nodes, at::kLong),
                                                   p_gc.narrow(0, 0, m_rp_start).reshape({-1, 3}));
        }
        for (size_t index = 0; index < coupled.size(); ++index)
        {
            if (coupled[index].empty())
                continue;
            const auto nodes = at::tensor(coupled[index], at::kLong);
            const auto center = at::tensor(at::ArrayRef<double>(m_assembly.m_reference_points[index].m_location), at::kDouble);
            const auto offset = p_reference.index_select(0, nodes) - center;
            const auto start = m_rp_start + 6 * index;
            const auto rotated = offset.matmul(rotation(p_gc.narrow(0, start + 3, 3)).t());
            displacement = displacement.index_copy(0, nodes, p_gc.narrow(0, start, 3) + rotated - offset);
        }
        return displacement;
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
            int start = m_rp_start + 6 * reference_index + 3;
            for (int rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
            {
                for (int component = 0; component < 3; ++component)
                {
                    entries.emplace_back(
                        start + rotation_axis, start + component,
                        p_force.segment<3>(3 * node_index)
                            .dot(p_kinematics.m_rotation_hessians[reference_index]
                                                                 [3 * rotation_axis + component] *
                                 offset));
                }
            }
        }
        Sparse result(size(), size());
        result.setFromTriplets(entries.begin(), entries.end());
        return result;
    }
} // namespace torchfea
