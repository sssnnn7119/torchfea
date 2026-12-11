#include "part/elements/dimension3/element_3d.h"

#include "part/elements/materials/base.h"

#include <c10/util/ArrayRef.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace torchfea
{
    Element3D::Element3D(ElementDefinition p_definition, const SolidQuadrature &p_quadrature,
                         const EmptyParameters &p_parameters)
        : TypedComponent(std::move(p_definition), p_parameters)
    {
        this->get_runtime().m_quadrature = p_quadrature;
    }
    const SolidQuadrature &Element3D::quadrature() const
    {
        return this->get_runtime().m_quadrature;
    }
    std::span<const std::span<const int64_t>> Element3D::get_surface_nodes() const
    {
        throw std::logic_error("A concrete solid type must supply its Abaqus face topology.");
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
    void Element3D::update(const torch::Tensor &p_nodes, const int64_t p_offset)
    {
        this->get_runtime().update(this->get_definition(), this->quadrature(), p_nodes, p_offset);
    }
    void Element3DRuntime::update(const ElementDefinition &p_definition, const SolidQuadrature &p_quadrature,
                                  const torch::Tensor &p_nodes, const int64_t p_offset)
    {
        const auto &definition = p_definition;
        const auto &rule = p_quadrature;
        TORCH_CHECK(definition.m_material, "Invalid solid element material.");
        TORCH_CHECK(definition.m_element_labels.size() == definition.m_elems.size(),
                    "Each solid connectivity row requires one element label.");
        const auto node_count = rule.m_derivatives.size(1);
        const auto element_count = static_cast<int64_t>(definition.m_elems.size());
        std::vector<int64_t> connectivity;
        connectivity.reserve(definition.m_elems.size() * static_cast<std::size_t>(node_count));
        for (const auto &element : definition.m_elems)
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
        const auto derivatives = rule.m_derivatives.to(p_nodes);
        const auto weights = rule.m_weights.to(p_nodes);
        const auto jacobian = torch::einsum("eai,qaj->eqij", {element_nodes, derivatives});
        const auto det = torch::linalg_det(jacobian);
        TORCH_CHECK(det.gt(0).all().item<bool>(), "Nonpositive reference volume in solid element.");
        const auto indices = nodes.unsqueeze(-1) * 3 + torch::arange(3, nodes.options()) + p_offset;
        Element3DRuntime runtime;
        runtime.m_quadrature = {derivatives, weights};
        runtime.m_jacobian = jacobian;
        runtime.m_indices = indices;
        runtime.m_tangent_indices = ForceAndTangent::coo_indices(indices.flatten(1));
        runtime.m_gradients = torch::einsum("qaj,eqji->eqai", {derivatives, torch::linalg_inv(jacobian)});
        runtime.m_weights = det * weights;
        runtime.m_material = definition.m_material->build_runtime(p_nodes.device());
        *this = std::move(runtime);
    }
    int64_t Element3DRuntime::get_num_elements() const
    {
        return this->m_indices.size(0);
    }
    int64_t Element3DRuntime::get_num_nodes_per_element() const
    {
        return this->m_indices.size(1);
    }
    void Element3DRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask.index_fill_(0, this->m_indices.flatten(), true);
    }
    torch::Tensor Element3DRuntime::_deformation(const torch::Tensor &p_rgc) const
    {
        const auto &runtime = *this;
        const auto u = p_rgc.index({runtime.m_indices});
        return torch::eye(3, u.options()) + torch::einsum("eai,eqaj->eqij", {u, runtime.m_gradients});
    }
    torch::Tensor Element3DRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto &runtime = *this;
        return (runtime.m_material->strain_energy_density_C3(this->_deformation(p_rgc)) * runtime.m_weights)
            .sum();
    }
    ForceAndTangent Element3DRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto &runtime = *this;
        const auto [stress, constitutive_tangent] =
            runtime.m_material->material_Constitutive_C3(this->_deformation(p_rgc), p_tangent);
        const auto &gradients = runtime.m_gradients;
        const auto force =
            torch::einsum("eqij,eqaj,eq->eai", {stress, gradients, runtime.m_weights}).flatten();
        return {{runtime.m_indices.flatten(), force},
                p_tangent ? runtime.m_tangent_indices : torch::empty({2, 0}, runtime.m_indices.options()),
                p_tangent ? torch::einsum("eqaj,eqijkl,eqbl,eq->eaibk",
                                          {gradients, constitutive_tangent, gradients, runtime.m_weights})
                                .flatten()
                          : p_rgc.slice(0, 0, 0)};
    }
    ForceContribution Element3DRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }
    ForceAndTangent Element3DRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }
    SolidQuadrature Element3D::make_rule(const std::span<const double> p_derivatives,
                                         const int64_t p_node_count, const std::span<const double> p_weights)
    {
        const auto derivatives =
            torch::tensor(c10::ArrayRef<double>(p_derivatives.data(), p_derivatives.size()), torch::kDouble)
                .reshape({static_cast<int64_t>(p_weights.size()), p_node_count, 3});
        const auto weights =
            torch::tensor(c10::ArrayRef<double>(p_weights.data(), p_weights.size()), torch::kDouble);
        return {derivatives, weights};
    }
}  // namespace torchfea
