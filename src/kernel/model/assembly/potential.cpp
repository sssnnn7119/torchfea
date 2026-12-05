#include "model/assembly/potential.h"
#include "model/elements/factory.h"
#include "model/loads/pressure_block.h"
#include <ATen/core/grad_mode.h>
#include <algorithm>
namespace torchfea
{
    Potential::Potential(const Assembly &p_assembly) : m_coordinates(p_assembly)
    {
        const auto &part = *p_assembly.m_instance.m_part;
        m_terms.push_back({make_element(part.m_elements, points(part.m_nodes)), 1, {}});
        for (const auto &pressure : p_assembly.m_loads)
        {
            if (pressure.m_instance != p_assembly.m_instance.m_name || !std::isfinite(pressure.m_value))
            {
                throw std::invalid_argument("Invalid pressure on " + pressure.m_instance);
            }
            m_terms.push_back({std::make_unique<PressureBlock>(part.m_surfaces.at(pressure.m_surface)),
                               pressure.m_value, {}});
        }
        prepare_tangent(part.m_nodes.size());
    }
    void Potential::prepare_tangent(size_t p_node_count)
    {
        if (p_node_count > static_cast<size_t>(INT32_MAX / 3))
        {
            throw std::length_error("Nodal tangent exceeds 32-bit capacity");
        }
        // Each connected node pair contributes a dense 3 by 3 block.
        std::vector<std::vector<int>> neighbors(p_node_count);
        for (const auto &term : m_terms)
        {
            const auto nodes = term.m_block->m_nodes.accessor<int64_t, 2>();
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
        for (auto &term : m_terms)
        {
            const auto nodes = term.m_block->m_nodes.accessor<int64_t, 2>();
            term.m_row_offsets = at::empty({nodes.size(1), nodes.size(0), nodes.size(1)}, at::kInt);
            auto offsets = term.m_row_offsets.accessor<int, 3>();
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
        }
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
        Vector force;
        Eigen::MatrixXd loads;
        if (p_derivatives)
        {
            force.setZero(full_dofs);
            loads.setZero(full_dofs, m_terms.size() - 1);
            m_full_tangent.coeffs().setZero();
        }
        for (size_t term_index = 0; term_index < m_terms.size(); ++term_index)
        {
            const auto &term = m_terms[term_index];
            const auto node_indices = term.m_block->m_nodes;
            // Limit dense material and element tangents to a batch, independent of mesh size.
            constexpr int64_t tangent_batch_size = 4096;
            const int64_t batch_size = p_derivatives ? tangent_batch_size : node_indices.size(0);
            for (int64_t first_cell = 0; first_cell < node_indices.size(0); first_cell += batch_size)
            {
                const auto count = std::min(batch_size, node_indices.size(0) - first_cell);
                const auto nodes = node_indices.narrow(0, first_cell, count);
                const auto local = kinematics.m_position.index({nodes});
                const auto response = term.m_block->evaluate(local, first_cell, p_derivatives);
                evaluation.m_energy += term.m_scale * response.m_energy.sum().item<double>();
                if (p_derivatives)
                {
                    add_derivatives(term_index, first_cell, response, force, loads);
                }
            }
        }
        if (p_derivatives)
        {
            const Sparse transpose = kinematics.m_jacobian.transpose();
            evaluation.m_residual = transpose * force;
            evaluation.m_tangent = transpose * (m_full_tangent * kinematics.m_jacobian) +
                                   m_coordinates.curvature(kinematics, force);
            evaluation.m_load_derivative = transpose * loads;
            evaluation.m_map = std::move(kinematics.m_jacobian);
        }
        return evaluation;
    }
    void Potential::add_derivatives(size_t p_term_index, int64_t p_first_cell, const CellResponse &p_response,
                                    Vector &p_force, Eigen::MatrixXd &p_loads)
    {
        const auto &term = m_terms[p_term_index];
        const auto nodes = term.m_block->m_nodes.accessor<int64_t, 2>();
        const auto offsets = term.m_row_offsets.accessor<int, 3>();
        const auto residual = p_response.m_residual.accessor<double, 2>();
        const auto tangent = p_response.m_tangent.accessor<double, 3>();
        const std::span<const int> column_starts(m_full_tangent.outerIndexPtr(), m_full_tangent.outerSize() + 1);
        auto values = m_full_tangent.coeffs();
        for (int64_t cell = 0; cell < residual.size(0); ++cell)
        {
            const auto block_cell = p_first_cell + cell;
            for (int column = 0; column < residual.size(1); ++column)
            {
                const int column_node = column / 3;
                const int global_column = 3 * nodes[block_cell][column_node] + column % 3;
                p_force[global_column] += term.m_scale * residual[cell][column];
                if (p_term_index)
                {
                    p_loads(global_column, p_term_index - 1) += residual[cell][column];
                }
                const int start = column_starts[global_column];
                for (int row_node = 0; row_node < nodes.size(1); ++row_node)
                {
                    const int slot = start + offsets[column_node][block_cell][row_node];
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        values[slot + axis] += term.m_scale * tangent[cell][3 * row_node + axis][column];
                    }
                }
            }
        }
    }
    Tensor Potential::positions(const Vector &p_generalized_coordinates) const
    {
        return m_coordinates.evaluate(p_generalized_coordinates, false).m_position;
    }

} // namespace torchfea
