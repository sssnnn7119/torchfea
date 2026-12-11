#include "model/instance.h"

#include "model/assembler.h"

#include <limits>

namespace torchfea
{
    namespace
    {
        /// Rotates reference nodes using the exponential of a rotation-vector skew matrix.
        ///
        /// @param[in] p_nodes Floating reference coordinates [node,3].
        /// @param[in] p_vector Floating rotation vector [3] in radians.
        /// @return Rotated coordinates retaining the input graphs.
        torch::Tensor rotate(const torch::Tensor &p_nodes, const torch::Tensor &p_vector)
        {
            const auto v = p_vector.to(p_nodes);
            TORCH_CHECK(v.numel() == 3 && v.dim() == 1 && p_vector.is_floating_point(),
                        "Expected a floating rotation vector [3].");
            const auto zero = torch::zeros_like(v[0]);
            const auto skew =
                torch::stack({zero, -v[2], v[1], v[2], zero, -v[0], -v[1], v[0], zero}).reshape({3, 3});
            return p_nodes.matmul(torch::linalg_matrix_exp(skew).t());
        }
    }  // namespace
    Instance::Instance(std::string p_name, InstanceDefinition p_definition,
                       const InstanceParameters &p_parameters)
        : TypedComponent(std::move(p_definition), p_parameters), m_name(std::move(p_name))
    {
    }
    int Instance::get_num_rgc_dofs() const
    {
        const auto count = this->_get_runtime().m_nodes.numel();
        TORCH_CHECK(count <= std::numeric_limits<int>::max(), "Instance coordinate count exceeds int.");
        return static_cast<int>(count);
    }
    void Instance::update(const Assembler &p_assembler)
    {
        const auto &part = p_assembler.get_part(this->get_definition().m_part_name);
        const auto &placement = this->_get_parameters();
        auto nodes = part.get_nodes().to(p_assembler.get_device(), torch::kDouble);
        if (placement.m_rotation.defined())
        {
            nodes = rotate(nodes, placement.m_rotation);
        }
        if (placement.m_translation.defined())
        {
            TORCH_CHECK(placement.m_translation.sizes() == at::IntArrayRef{3} &&
                            placement.m_translation.is_floating_point(),
                        "Expected floating translation [3].");
            nodes = nodes + placement.m_translation.to(nodes);
        }
        InstanceRuntime runtime{nodes, {}};
        for (const auto &[name, block] : part.get_definition().m_elements)
        {
            TORCH_CHECK(block, "Missing element block: ", name);
            auto element = std::make_unique<BaseElement>(block->get_definition(), block->quadrature(),
                                                         block->get_parameters());
            element->update(nodes, p_assembler.get_rgc_slice(this->m_name).first);
            runtime.m_blocks.push_back(std::move(element));
        }
        this->_get_runtime() = std::move(runtime);
    }
    void Instance::set_required_DoFs(torch::Tensor &p_mask) const
    {
        for (const auto &block : this->_get_runtime().m_blocks)
        {
            block->set_required_DoFs(p_mask);
        }
    }
    torch::Tensor Instance::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        auto energy = torch::zeros({}, p_rgc.options());
        for (const auto &block : this->_get_runtime().m_blocks)
        {
            energy = energy + block->get_potential_energy(p_rgc);
        }
        return energy;
    }
    ForceAndTangent Instance::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        std::vector<torch::Tensor> indices;
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> rows;
        std::vector<torch::Tensor> values;
        for (const auto &block : this->_get_runtime().m_blocks)
        {
            if (p_tangent)
            {
                auto response = block->get_force_and_tangent(p_rgc);
                indices.push_back(response.m_force.m_indices);
                forces.push_back(response.m_force.m_values);
                rows.push_back(response.m_indices);
                values.push_back(response.m_values);
            }
            else
            {
                auto force = block->get_force(p_rgc);
                indices.push_back(force.m_indices);
                forces.push_back(force.m_values);
            }
        }
        const auto empty = p_rgc.slice(0, 0, 0);
        return {{indices.empty() ? empty.to(torch::kLong) : torch::cat(indices),
                 forces.empty() ? empty : torch::cat(forces)},
                rows.empty() ? torch::empty({2, 0}, p_rgc.options().dtype(torch::kLong))
                             : torch::cat(rows, 1),
                values.empty() ? empty : torch::cat(values)};
    }
    ForceContribution Instance::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }
    ForceAndTangent Instance::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }
}  // namespace torchfea
