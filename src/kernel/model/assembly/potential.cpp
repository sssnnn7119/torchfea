#include "model/assembly/potential.h"
#include <ATen/core/grad_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <algorithm>
namespace torchfea
{
    Potential::Potential(const AssemblySnapshot &p_assembly, Tensor p_reference, bool p_with_tangent)
        : m_coordinates(p_assembly.m_instance, p_assembly.m_reference_points), m_device(p_assembly.m_device),
          m_reference(p_reference.defined() ? std::move(p_reference) : points(p_assembly.m_instance.m_part->m_nodes)),
          m_device_reference(m_reference.to(m_device)), m_elements(p_assembly.initialize_elements(m_device_reference))
    {
        m_loads.reserve(p_assembly.m_loads.size());
        for (const auto &definition : p_assembly.m_loads)
        {
            auto load = make_load(definition.m_kind);
            load->initialize(definition, *p_assembly.m_instance.m_part, m_device_reference);
            m_loads.push_back(std::move(load));
            m_work_conditions.m_load_names.insert(m_work_conditions.m_load_names.end(),
                                                  definition.values().size(), definition.m_name);
        }
        m_coordinates.define_required_dofs(p_assembly, m_loads);
        m_work_conditions.m_load_values = p_assembly.load_parameters();
        m_load_parameters = at::tensor(m_work_conditions.m_load_values, at::kDouble);
        m_device_load_parameters = m_load_parameters.to(m_device);
        if (std::any_of(p_assembly.m_loads.begin(), p_assembly.m_loads.end(),
                        [](const Load &p_load) { return p_load.m_reference >= 0; }))
        {
            const auto force =
                m_coordinates.reference_load_residual(m_load_parameters);
            m_reference_force = Eigen::Map<const Vector>(force.const_data_ptr<double>(), force.numel());
        }
        if (p_with_tangent)
            prepare_tangent(m_reference.size(0));
    }

    template <typename Visitor> void Potential::visit_nodal_groups(Visitor p_visit) const
    {
        size_t group_index = 0;
        for (const auto &element : m_elements)
        {
            p_visit(element->cells(), group_index++,
                [&](const Tensor &p_positions, int64_t p_first_cell, const Tensor &, bool p_derivatives,
                    bool p_tangent) {
                    return element->evaluate(p_positions, p_first_cell, p_derivatives, p_tangent);
                });
        }
        int64_t parameter_offset = 0;
        for (const auto &load : m_loads)
        {
            const auto &groups = load->nodal_cells();
            const int64_t parameter_count = load->parameter_count();
            for (size_t group = 0; group < groups.size(); ++group)
            {
                p_visit(groups[group], group_index++,
                    [&](const Tensor &p_positions, int64_t p_first_cell, const Tensor &p_loads,
                        bool p_derivatives, bool p_tangent) {
                        const auto parameters = p_loads.narrow(0, parameter_offset, parameter_count);
                        return load->evaluate(p_positions, group, p_first_cell, parameters, p_derivatives, p_tangent);
                    });
            }
            parameter_offset += parameter_count;
        }
    }

    Tensor Potential::potential_energy(const Tensor &p_gc, const Tensor &p_loads) const
    {
        const auto positions = m_device_reference + m_coordinates.displacement(p_gc, m_reference).to(m_device);
        const auto loads = p_loads.to(m_device);
        auto total = p_gc.dot(m_coordinates.reference_load_residual(p_loads));
        visit_nodal_groups([&](const Tensor &p_cells, size_t, const auto &p_evaluate) {
            const auto response = p_evaluate(positions.index({p_cells}), 0, loads, false, false);
            total = total + response.m_energy.sum().to(p_gc.device());
        });
        return total;
    }

    Tensor Potential::assemble_force(const Tensor &p_gc, const Tensor &p_loads) const
    {
        const auto displacement = m_coordinates.displacement(p_gc, m_reference);
        const auto positions = m_device_reference + displacement.to(m_device);
        const auto loads = p_loads.to(m_device);
        auto force = at::zeros_like(positions);
        visit_nodal_groups([&](const Tensor &p_cells, size_t, const auto &p_evaluate) {
            const auto response = p_evaluate(positions.index({p_cells}), 0, loads, true, false);
            force = force.index_add(0, p_cells.flatten(), response.m_residual.reshape({-1, 3}));
        });
        // Apply the transpose of the coordinate map, retaining its reference-geometry derivative.
        return torch::autograd::grad({displacement}, {p_gc}, {force.to(p_gc.device())}, true, true).front() +
               m_coordinates.reference_load_residual(p_loads);
    }
    void Potential::prepare_tangent(size_t p_node_count)
    {
        if (p_node_count > static_cast<size_t>(INT32_MAX / 3))
        {
            throw std::length_error("Nodal tangent exceeds 32-bit capacity");
        }
        std::vector<Tensor> connectivity;
        visit_nodal_groups([&](const Tensor &p_cells, size_t, const auto &) {
            connectivity.push_back(p_cells.cpu());
        });

        // Each connected node pair contributes a dense 3 by 3 block.
        std::vector<std::vector<int>> neighbors(p_node_count);
        for (const auto &host_nodes : connectivity)
        {
            const auto nodes = host_nodes.accessor<int64_t, 2>();
            for (int cell = 0; cell < nodes.size(0); ++cell)
            {
                for (int column = 0; column < nodes.size(1); ++column)
                {
                    auto &rows = neighbors[nodes[cell][column]];
                    for (int row = 0; row < nodes.size(1); ++row)
                    {
                        rows.push_back(static_cast<int>(nodes[cell][row]));
                    }
                }
            }
        }
        int64_t nonzeros = 0;
        for (auto &rows : neighbors)
        {
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            nonzeros += 9 * static_cast<int64_t>(rows.size());
        }
        if (nonzeros > INT32_MAX)
        {
            throw std::length_error("Sparse tangent exceeds 32-bit capacity");
        }
        m_full_tangent.resize(3 * p_node_count, 3 * p_node_count);
        m_full_tangent.reserve(nonzeros);
        for (int column = 0; column < m_full_tangent.cols(); ++column)
        {
            m_full_tangent.startVec(column);
            for (const int node : neighbors[column / 3])
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    m_full_tangent.insertBack(3 * node + axis, column) = 0;
                }
            }
        }
        m_full_tangent.finalize();
        if (m_device.is_cuda())
        {
            m_column_starts = at::tensor(at::ArrayRef<int>(m_full_tangent.outerIndexPtr(),
                                                          m_full_tangent.outerSize() + 1), at::kInt).to(m_device);
            m_axes = at::arange(3, at::TensorOptions().dtype(at::kLong).device(m_device));
        }
        m_row_offsets.reserve(connectivity.size());
        for (const auto &host_nodes : connectivity)
        {
            const auto nodes = host_nodes.accessor<int64_t, 2>();
            const auto row_offsets = at::empty({nodes.size(1), nodes.size(0), nodes.size(1)}, at::kInt);
            auto offsets = row_offsets.accessor<int, 3>();
            for (int column = 0; column < nodes.size(1); ++column)
            {
                for (int cell = 0; cell < nodes.size(0); ++cell)
                {
                    const auto &rows = neighbors[nodes[cell][column]];
                    for (int row = 0; row < nodes.size(1); ++row)
                    {
                        const auto slot = std::lower_bound(rows.begin(), rows.end(), nodes[cell][row]);
                        offsets[column][cell][row] = static_cast<int>(3 * (slot - rows.begin()));
                    }
                }
            }
            m_row_offsets.push_back(row_offsets.to(m_device));
        }
    }
    void Potential::set_load_factor(double p_factor)
    {
        m_load_factor = p_factor;
    }

    int Potential::size() const
    {
        return m_coordinates.size();
    }
    Evaluation Potential::evaluate(const Vector &p_generalized_coordinates, bool p_derivatives)
    {
        at::AutoGradMode enable_grad(p_derivatives);
        auto kinematics = m_coordinates.evaluate(p_generalized_coordinates, p_derivatives);
        Evaluation evaluation;
        const int full_dofs = kinematics.m_position.numel();
        const auto positions = kinematics.m_position.to(m_device);
        const auto loads = m_device_load_parameters * m_load_factor;
        Vector force;
        Tensor device_force, device_tangent;
        auto energy = positions.new_zeros({});
        if (p_derivatives)
        {
            force.setZero(full_dofs);
            if (m_device.is_cuda())
            {
                device_force = positions.new_zeros({full_dofs});
                device_tangent = positions.new_zeros({m_full_tangent.nonZeros()});
            }
            else
                m_full_tangent.coeffs().setZero();
        }
        visit_nodal_groups([&](const Tensor &p_cells, size_t p_group, const auto &p_evaluate) {
            // Limit dense material and element tangents to a batch, independent of mesh size.
            constexpr int64_t tangent_batch_size = 4096;
            const int64_t batch_size = p_derivatives ? tangent_batch_size : p_cells.size(0);
            for (int64_t first_cell = 0; first_cell < p_cells.size(0); first_cell += batch_size)
            {
                const auto count = std::min(batch_size, p_cells.size(0) - first_cell);
                const auto nodes = p_cells.narrow(0, first_cell, count);
                const auto response = p_evaluate(positions.index({nodes}), first_cell, loads,
                                                 p_derivatives, p_derivatives);
                energy += response.m_energy.sum();
                if (p_derivatives && m_device.is_cuda())
                {
                    // Map each local row/column to its existing slot in the compressed nodal tangent.
                    const auto width = nodes.size(1);
                    const auto dofs = nodes.unsqueeze(-1) * 3 + m_axes;
                    const auto starts = m_column_starts.index({dofs}).view({count, 1, 1, width, 3});
                    const auto offsets = m_row_offsets[p_group].narrow(1, first_cell, count).permute({1, 2, 0});
                    const auto slots = starts + offsets.reshape({count, width, 1, width, 1}) +
                                       m_axes.view({1, 1, 3, 1, 1});
                    device_force.index_add_(0, dofs.flatten(), response.m_residual.flatten());
                    device_tangent.index_add_(0, slots.flatten(), response.m_tangent.flatten());
                }
                else if (p_derivatives)
                {
                    add_derivatives(nodes, p_group, first_cell, response, force);
                }
            }
        });
        evaluation.m_energy = energy.item<double>();
        if (p_derivatives)
        {
            if (m_device.is_cuda())
            {
                at::from_blob(force.data(), {full_dofs}, at::kDouble).copy_(device_force);
                at::from_blob(m_full_tangent.valuePtr(), {m_full_tangent.nonZeros()}, at::kDouble)
                    .copy_(device_tangent);
            }
            const Sparse transpose = kinematics.m_jacobian.transpose();
            evaluation.m_residual = transpose * force;
            evaluation.m_tangent = transpose * (m_full_tangent * kinematics.m_jacobian) +
                                   m_coordinates.curvature(kinematics, force);
        }
        if (m_reference_force.size())
        {
            evaluation.m_energy += m_load_factor * p_generalized_coordinates.dot(m_reference_force);
            if (p_derivatives)
                evaluation.m_residual += m_load_factor * m_reference_force;
        }
        return evaluation;
    }
    void Potential::add_derivatives(const Tensor &p_nodes, size_t p_group, int64_t p_first_cell,
                                    const EnergyEvaluation &p_response, Vector &p_force)
    {
        const auto nodes = p_nodes.accessor<int64_t, 2>();
        const auto offsets = m_row_offsets[p_group].accessor<int, 3>();
        const auto residual = p_response.m_residual.accessor<double, 2>();
        const auto tangent = p_response.m_tangent.accessor<double, 3>();
        const std::span<const int> column_starts(m_full_tangent.outerIndexPtr(),
                                                 m_full_tangent.outerSize() + 1);
        auto values = m_full_tangent.coeffs();
        for (int64_t cell = 0; cell < residual.size(0); ++cell)
        {
            const auto group_cell = p_first_cell + cell;
            for (int column = 0; column < residual.size(1); ++column)
            {
                const int column_node = column / 3;
                const int global_column = 3 * nodes[cell][column_node] + column % 3;
                p_force[global_column] += residual[cell][column];
                const int start = column_starts[global_column];
                for (int row_node = 0; row_node < nodes.size(1); ++row_node)
                {
                    const int slot = start + offsets[column_node][group_cell][row_node];
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        values[slot + axis] += tangent[cell][3 * row_node + axis][column];
                    }
                }
            }
        }
    }
    Tensor Potential::displacement(const Vector &p_generalized_coordinates) const
    {
        return m_coordinates.evaluate(p_generalized_coordinates, false).m_position - m_reference;
    }

} // namespace torchfea
