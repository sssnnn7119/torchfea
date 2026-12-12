#include "part/elements/dimension3/element_3d.h"

#include "part/elements/materials/base.h"

#include <c10/util/ArrayRef.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace torchfea
{
    Element3DRuntime::Element3DRuntime(const Element3DDefinition &p_definition, const SolidQuadrature &p_rule,
                                       const torch::Tensor &p_nodes, const int64_t p_offset,
                                       std::shared_ptr<const MaterialsBaseRuntime> p_material)
        : m_material_runtime(std::move(p_material))
    {
        TORCH_CHECK(this->m_material_runtime, "Invalid solid element material.");
        TORCH_CHECK(p_definition.m_element_labels.size() == p_definition.m_elems.size(),
                    "Each solid connectivity row requires one element label.");
        const auto node_count = p_rule.m_derivatives.size(1);
        const auto element_count = static_cast<int64_t>(p_definition.m_elems.size());
        std::vector<int64_t> connectivity;
        connectivity.reserve(p_definition.m_elems.size() * static_cast<std::size_t>(node_count));
        for (const auto &element : p_definition.m_elems)
        {
            TORCH_CHECK(element.size() == static_cast<std::size_t>(node_count),
                        "Solid connectivity row width must match the element type.");
            connectivity.insert(connectivity.end(), element.begin(), element.end());
        }
        const auto nodes =
            torch::tensor(connectivity, torch::TensorOptions().dtype(torch::kLong).device(p_nodes.device()))
                .reshape({element_count, node_count});
        const auto element_nodes =
            p_nodes.index_select(0, nodes.flatten()).view({nodes.size(0), nodes.size(1), 3});
        const auto derivatives = p_rule.m_derivatives.to(p_nodes);
        const auto weights = p_rule.m_weights.to(p_nodes);
        const auto jacobian = torch::einsum("eai,qaj->eqij", {element_nodes, derivatives});
        const auto det = torch::linalg_det(jacobian);
        TORCH_CHECK(det.gt(0).all().item<bool>(), "Nonpositive reference volume in solid element.");
        const auto indices = nodes.unsqueeze(-1) * 3 + torch::arange(3, nodes.options()) + p_offset;
        this->m_quadrature = {derivatives, weights,
                              p_rule.m_shape.defined() ? p_rule.m_shape.to(p_nodes) : torch::Tensor{}};
        this->m_jacobian = jacobian;
        this->m_indices = indices;
        std::tie(this->m_tangent_indices, this->m_index_matrix_coalesce) =
            ForceAndTangent::coo_indices({nodes}, p_nodes.size(0), p_offset);
        this->m_gradients = torch::einsum("qaj,eqji->eqai", {derivatives, torch::linalg_inv(jacobian)});
        this->m_weights = det * weights;
        this->m_device = p_nodes.device();
    }

    int64_t Element3DRuntime::get_num_elements() const
    {
        return this->m_indices.size(0);
    }

    int64_t Element3DRuntime::get_num_nodes_per_element() const
    {
        return this->m_indices.size(1);
    }

    torch::Tensor Element3DRuntime::get_jacobian() const
    {
        const at::AutoGradMode guard(true);
        return this->m_jacobian.clone();
    }

    torch::Tensor Element3DRuntime::get_gradients() const
    {
        const at::AutoGradMode guard(true);
        return this->m_gradients.clone();
    }

    torch::Tensor Element3DRuntime::get_weights() const
    {
        const at::AutoGradMode guard(true);
        return this->m_weights.clone();
    }

    void Element3DRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask.index_fill_(0, this->m_indices.flatten(), true);
    }

    torch::Tensor Element3DRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto &runtime = *this;
        return (runtime.m_material_runtime->strain_energy_density_C3(this->_deformation(p_rgc)) * runtime.m_weights)
            .sum();
    }

    ForceContribution Element3DRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }

    ForceAndTangent Element3DRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }

    torch::Tensor Element3DRuntime::_deformation(const torch::Tensor &p_rgc) const
    {
        const auto &runtime = *this;
        const auto u = p_rgc.index({runtime.m_indices});
        return torch::eye(3, u.options()) + torch::einsum("eai,eqaj->eqij", {u, runtime.m_gradients});
    }

    ForceAndTangent Element3DRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto &runtime = *this;
        const auto [stress, constitutive_tangent] =
            runtime.m_material_runtime->material_Constitutive_C3(this->_deformation(p_rgc), p_tangent);
        const auto &gradients = runtime.m_gradients;
        const auto force =
            torch::einsum("eqij,eqaj,eq->eai", {stress, gradients, runtime.m_weights}).flatten();
        if (!p_tangent)
        {
            return {{runtime.m_indices.flatten(), force}, {}, {}};
        }

        // Adjacent elements contribute to the same 3x3 block before the instance rotates it.
        const auto blocks = torch::einsum("eqaj,eqijkl,eqbl,eq->eabik",
                                          {gradients, constitutive_tangent, gradients, runtime.m_weights});
        const auto values = blocks.new_zeros({runtime.m_tangent_indices.size(1) / 9, 9})
                                .index_add_(0, runtime.m_index_matrix_coalesce, blocks.reshape({-1, 9}));
        return {{runtime.m_indices.flatten(), force}, runtime.m_tangent_indices, values.flatten()};
    }

    void Element3D::bind_parent(std::weak_ptr<const Part> p_parent)
    {
        this->BaseElement::bind_parent(std::move(p_parent));
        this->m_material->bind_parent(this->weak_from_this());
    }

    Element3D::Element3D(const Element3DDefinition &p_definition)
    {
        TORCH_CHECK(p_definition.m_material_def, "A solid element requires a material definition.");
        this->m_material = p_definition.m_material_def->create_component();
    }

    SolidQuadrature Element3D::make_rule(const std::span<const double> p_shape,
                                         const int64_t p_node_count, const std::span<const double> p_weights)
    {
        const auto shape =
            torch::tensor(c10::ArrayRef<double>(p_shape.data(), p_shape.size()), torch::kDouble)
                .reshape({static_cast<int64_t>(p_weights.size()), p_node_count, 4});
        const auto weights =
            torch::tensor(c10::ArrayRef<double>(p_weights.data(), p_weights.size()), torch::kDouble);
        return {shape.slice(2, 1).contiguous(), weights, shape.select(2, 0).contiguous()};
    }
}  // namespace torchfea
