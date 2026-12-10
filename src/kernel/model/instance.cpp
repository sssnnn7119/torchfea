#include "model/assembler.h"
#include <limits>

namespace torchfea
{
    namespace
    {
        torch::Tensor deformation(const ElementRuntime &p_block, const torch::Tensor &p_rgc)
        {
            const auto u = p_rgc.index({p_block.m_indices});
            return torch::eye(3, u.options()) + torch::einsum("eai,eqaj->eqij", {u, p_block.m_gradients});
        }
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
    Instance::Instance(std::string p_name, InstanceDefinition p_definition, InstanceParameters p_parameters)
        : TypedComponent(std::move(p_definition), std::move(p_parameters)), m_name(std::move(p_name))
    {
    }
    int Instance::get_num_rgc_dofs() const
    {
        const auto count = this->m_runtime.m_nodes.numel();
        TORCH_CHECK(count <= std::numeric_limits<int>::max(), "Instance coordinate count exceeds int.");
        return static_cast<int>(count);
    }
    void Instance::update(const Assembler &p_assembler)
    {
        const auto &part = p_assembler.part(this->get_definition().m_part_name);
        const auto &placement = this->get_parameters();
        auto nodes = part.get_nodes().to(p_assembler.device(), torch::kDouble);
        if (placement.m_rotation.defined())
            nodes = rotate(nodes, placement.m_rotation);
        if (placement.m_translation.defined())
        {
            TORCH_CHECK(placement.m_translation.sizes() == at::IntArrayRef{3} &&
                            placement.m_translation.is_floating_point(),
                        "Expected floating translation [3].");
            nodes = nodes + placement.m_translation.to(nodes);
        }
        Runtime runtime{nodes, {}};
        for (const auto &[name, block] : part.get_definition().m_elements)
        {
            TORCH_CHECK(block, "Missing element block: ", name);
            runtime.m_blocks.push_back(block->prepare(nodes, p_assembler.rgc_slice(this->m_name).first));
        }
        this->m_runtime = std::move(runtime);
    }
    void Instance::set_required_DoFs(torch::Tensor &p_mask) const
    {
        for (const auto &block : this->m_runtime.m_blocks)
            p_mask.index_fill_(0, block.m_indices.flatten(), true);
    }
    torch::Tensor Instance::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        auto energy = torch::zeros({}, p_rgc.options());
        for (const auto &block : this->m_runtime.m_blocks)
            energy = energy +
                     (block.m_material->strain_energy_density_C3(deformation(block, p_rgc)) * block.m_weights)
                         .sum();
        return energy;
    }
    ForceAndTangent Instance::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        std::vector<torch::Tensor> indices, forces, rows, values;
        for (const auto &block : this->m_runtime.m_blocks)
        {
            const auto [P, A] =
                block.m_material->material_Constitutive_C3(deformation(block, p_rgc), p_tangent);
            const auto &G = block.m_gradients;
            indices.push_back(block.m_indices.flatten());
            forces.push_back(torch::einsum("eqij,eqaj,eq->eai", {P, G, block.m_weights}).flatten());
            if (p_tangent)
            {
                rows.push_back(block.m_tangent_indices);
                values.push_back(
                    torch::einsum("eqaj,eqijkl,eqbl,eq->eaibk", {G, A, G, block.m_weights}).flatten());
            }
        }
        const auto empty = p_rgc.slice(0, 0, 0);
        return {
            {indices.empty() ? empty.to(torch::kLong) : torch::cat(indices),
             forces.empty() ? empty : torch::cat(forces)},
            rows.empty() ? torch::empty({2, 0}, p_rgc.options().dtype(torch::kLong)) : torch::cat(rows, 1),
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
