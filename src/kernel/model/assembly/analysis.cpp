#include "model/assembly/analysis.h"
#include <ATen/core/grad_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <algorithm>
namespace torchfea
{
    AssemblyAnalysis::AssemblyAnalysis(const AssemblySnapshot &p_assembly, Tensor p_reference,
                                       const Tensor &p_load_parameters, bool p_with_tangent)
        : m_coordinates(p_assembly.m_instance, p_assembly.m_reference_points), m_device(p_assembly.m_device),
          m_reference(p_reference.defined() ? std::move(p_reference) : points(p_assembly.m_instance.m_part->m_nodes)),
          m_device_reference(m_reference.to(m_device)), m_elements(p_assembly.initialize_elements(m_device_reference)),
          m_loads(p_assembly.m_loads)
    {
        m_work_conditions.m_load_values = p_assembly.load_parameters();
        const auto working_parameters =
            (p_load_parameters.defined() ? p_load_parameters : at::tensor(m_work_conditions.m_load_values, at::kDouble))
                .to(m_device);
        int64_t parameter_offset = 0;
        for (auto &entry : m_loads)
        {
            auto &load = entry.object();
            const auto parameter_count = load.parameters().numel();
            // Reference data uses the prescribed values even when evaluation uses a design tensor.
            load.initialize(*this);
            load.set_parameters(working_parameters.narrow(0, parameter_offset, parameter_count));
            m_work_conditions.m_load_names.insert(m_work_conditions.m_load_names.end(),
                                                  parameter_count, entry.m_name);
            parameter_offset += parameter_count;
        }
        m_coordinates.define_required_dofs(p_assembly);
        m_axes = at::arange(3, at::TensorOptions().dtype(at::kLong).device(m_device));
        if (p_with_tangent)
            prepare_tangent(m_reference.size(0));
    }

    Tensor AssemblyAnalysis::potential_energy(const Tensor &p_gc) const
    {
        const auto rgc = m_coordinates.redundant_vector(p_gc, m_reference).to(m_device);
        const auto positions = m_device_reference + rgc.narrow(0, 0, m_reference.numel()).view_as(m_reference);
        auto total = rgc.narrow(0, 0, 0).sum();
        for (const auto &element : m_elements)
        {
            const auto response = element->evaluate(positions.index({element->cells()}), 0, false, false);
            total = total + response.m_energy.sum();
        }
        for (const auto &entry : m_loads)
        {
            const auto &load = entry.object();
            const auto energy = load.potential_energy(rgc);
            if (energy.defined())
                total = total + load.response_weight(m_load_factor) * energy;
        }
        return total.to(p_gc.device());
    }

    Tensor AssemblyAnalysis::assemble_force(const Tensor &p_gc) const
    {
        const auto rgc = m_coordinates.redundant_vector(p_gc, m_reference);
        const auto device_rgc = rgc.to(m_device);
        const auto positions = m_device_reference + device_rgc.narrow(0, 0, m_reference.numel()).view_as(m_reference);
        auto force = at::zeros_like(device_rgc);
        for (const auto &element : m_elements)
        {
            const auto &cells = element->cells();
            const auto response = element->evaluate(positions.index({cells}), 0, true, false);
            const auto dofs = cells.unsqueeze(-1) * 3 + m_axes;
            force = force.index_add(0, dofs.flatten(), response.m_residual.flatten());
        }
        for (const auto &entry : m_loads)
        {
            const auto &load = entry.object();
            const auto response = load.assemble_rgc(device_rgc, false);
            if (response.m_residual.m_values.defined())
                force = force.index_add(0, response.m_residual.m_indices,
                                        load.response_weight(m_load_factor) * response.m_residual.m_values);
        }
        // Apply the transpose of the coordinate map, retaining its reference-geometry derivative.
        return torch::autograd::grad({rgc}, {p_gc}, {force.to(p_gc.device())}, true, true).front();
    }
    void AssemblyAnalysis::prepare_tangent(size_t p_node_count)
    {
        if (p_node_count > static_cast<size_t>(INT32_MAX / 3))
        {
            throw std::length_error("Nodal tangent exceeds 32-bit capacity");
        }
        std::vector<Tensor> connectivity;
        connectivity.reserve(m_elements.size());
        for (const auto &element : m_elements)
            connectivity.push_back(element->cells().cpu());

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
        m_full_tangent.resize(m_coordinates.redundant_size(), m_coordinates.redundant_size());
        m_full_tangent.reserve(nonzeros);
        for (int column = 0; column < m_full_tangent.cols(); ++column)
        {
            m_full_tangent.startVec(column);
            if (static_cast<size_t>(column) >= 3 * p_node_count)
                continue;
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
    void AssemblyAnalysis::set_load_factor(double p_factor)
    {
        m_load_factor = p_factor;
    }

    int AssemblyAnalysis::size() const
    {
        return m_coordinates.size();
    }
    Evaluation AssemblyAnalysis::evaluate(const Vector &p_generalized_coordinates, bool p_derivatives)
    {
        at::AutoGradMode enable_grad(p_derivatives);
        const auto kinematics = m_coordinates.evaluate(p_generalized_coordinates, p_derivatives);
        Evaluation evaluation;
        const auto rgc = kinematics.m_rgc.to(m_device);
        const auto positions = kinematics.m_position.to(m_device);
        Tensor force, device_tangent;
        std::vector<Triplet> indexed_entries;
        auto energy = positions.new_zeros({});
        if (p_derivatives)
        {
            force = at::zeros_like(rgc);
            if (m_device.is_cuda())
                device_tangent = positions.new_zeros({m_full_tangent.nonZeros()});
            else
                m_full_tangent.coeffs().setZero();
        }
        for (size_t element_index = 0; element_index < m_elements.size(); ++element_index)
        {
            const auto &element = *m_elements[element_index];
            const auto &cells = element.cells();
            // Limit dense material and element tangents to a batch, independent of mesh size.
            constexpr int64_t tangent_batch_size = 4096;
            const auto batch_size = p_derivatives ? tangent_batch_size : cells.size(0);
            for (int64_t first_cell = 0; first_cell < cells.size(0); first_cell += batch_size)
            {
                const auto count = std::min(batch_size, cells.size(0) - first_cell);
                const auto nodes = cells.narrow(0, first_cell, count);
                const auto response = element.evaluate(positions.index({nodes}), first_cell,
                                                       p_derivatives, p_derivatives);
                energy += response.m_energy.sum();
                if (!p_derivatives)
                    continue;
                const auto dofs = nodes.unsqueeze(-1) * 3 + m_axes;
                force.index_add_(0, dofs.flatten(), response.m_residual.flatten());
                if (!response.m_tangent.defined())
                    continue;
                if (m_device.is_cuda())
                {
                    // Map each local row/column to its existing slot in the compressed nodal tangent.
                    const auto width = nodes.size(1);
                    const auto starts = m_column_starts.index({dofs}).view({count, 1, 1, width, 3});
                    const auto offsets = m_row_offsets[element_index].narrow(1, first_cell, count).permute({1, 2, 0});
                    const auto slots = starts + offsets.reshape({count, width, 1, width, 1}) +
                                       m_axes.view({1, 1, 3, 1, 1});
                    device_tangent.index_add_(0, slots.flatten(), response.m_tangent.flatten());
                }
                else
                    add_nodal_tangent(nodes, element_index, first_cell, response.m_tangent);
            }
        }
        for (const auto &entry : m_loads)
        {
            const auto &load = entry.object();
            const auto weight = load.response_weight(m_load_factor);
            const auto load_energy = load.potential_energy(rgc);
            if (load_energy.defined())
                energy += weight * load_energy;
            if (!p_derivatives)
                continue;
            auto response = load.assemble_rgc(rgc);
            if (response.m_residual.m_values.defined())
                force.index_add_(0, response.m_residual.m_indices, weight * response.m_residual.m_values);
            if (response.m_tangent.m_values.defined())
            {
                if (weight != 1.)
                    response.m_tangent.m_values = weight * response.m_tangent.m_values;
                append_tangent(response.m_tangent, indexed_entries);
            }
        }
        evaluation.m_energy = energy.item<double>();
        if (p_derivatives)
        {
            if (m_device.is_cuda())
                at::from_blob(m_full_tangent.valuePtr(), {m_full_tangent.nonZeros()}, at::kDouble)
                    .copy_(device_tangent);
            const auto host_force = force.cpu().contiguous();
            const Eigen::Map<const Vector> residual(host_force.const_data_ptr<double>(), host_force.numel());
            const Sparse transpose = kinematics.m_jacobian.transpose();
            evaluation.m_residual = transpose * residual;
            Sparse combined_tangent;
            if (!indexed_entries.empty())
            {
                Sparse indexed_tangent(m_full_tangent.rows(), m_full_tangent.cols());
                indexed_tangent.setFromTriplets(indexed_entries.begin(), indexed_entries.end());
                combined_tangent = m_full_tangent + indexed_tangent;
            }
            const auto &full_tangent = indexed_entries.empty() ? m_full_tangent : combined_tangent;
            evaluation.m_tangent = transpose * (full_tangent * kinematics.m_jacobian) +
                                   m_coordinates.curvature(kinematics, residual);
        }
        return evaluation;
    }
    void AssemblyAnalysis::add_nodal_tangent(const Tensor &p_nodes, size_t p_element_index, int64_t p_first_cell,
                                            const Tensor &p_tangent)
    {
        const auto nodes = p_nodes.accessor<int64_t, 2>();
        const auto offsets = m_row_offsets[p_element_index].accessor<int, 3>();
        const auto tangent = p_tangent.accessor<double, 3>();
        const std::span<const int> column_starts(m_full_tangent.outerIndexPtr(),
                                                 m_full_tangent.outerSize() + 1);
        auto values = m_full_tangent.coeffs();
        for (int64_t cell = 0; cell < tangent.size(0); ++cell)
        {
            const auto group_cell = p_first_cell + cell;
            for (int column = 0; column < tangent.size(2); ++column)
            {
                const int column_node = column / 3;
                const int global_column = 3 * nodes[cell][column_node] + column % 3;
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

    void AssemblyAnalysis::append_tangent(const CoordinateTangent &p_tangent, std::vector<Triplet> &p_entries) const
    {
        const auto host_rows = p_tangent.m_rows.cpu();
        const auto host_columns = p_tangent.m_columns.cpu();
        const auto host_values = p_tangent.m_values.cpu();
        const auto rows = host_rows.accessor<int64_t, 1>();
        const auto columns = host_columns.accessor<int64_t, 1>();
        const auto values = host_values.accessor<double, 1>();
        const auto dof_count = static_cast<int64_t>(m_coordinates.redundant_size());
        TORCH_CHECK_VALUE(rows.size(0) == values.size(0) && columns.size(0) == values.size(0),
                          "COO tangent indices and values have different lengths");
        for (int64_t entry = 0; entry < values.size(0); ++entry)
        {
            const auto row = rows[entry];
            const auto column = columns[entry];
            TORCH_CHECK_INDEX(row >= 0 && row < dof_count && column >= 0 && column < dof_count,
                              "COO tangent indices are outside the redundant coordinates");
            p_entries.emplace_back(static_cast<int>(row), static_cast<int>(column), values[entry]);
        }
    }
    Tensor AssemblyAnalysis::displacement(const Vector &p_generalized_coordinates) const
    {
        return m_coordinates.evaluate(p_generalized_coordinates, false).m_position - m_reference;
    }

} // namespace torchfea
