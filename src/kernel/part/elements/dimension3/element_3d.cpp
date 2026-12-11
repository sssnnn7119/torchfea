#include "part/elements/dimension3/element_3d.h"

#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/neo_hookean.h"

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
        : TypedComponent(std::move(p_definition), p_parameters), m_rule(p_quadrature)
    {
    }
    const SolidQuadrature &Element3D::quadrature() const
    {
        return this->m_rule;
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
    std::shared_ptr<const BaseElementRuntime>
    Element3D::create_runtime(const torch::Tensor &p_nodes, std::shared_ptr<const MaterialsBaseRuntime> &p_material) const
    {
        return std::make_shared<Element3DRuntime>(*this, p_nodes, p_material);
    }
    void Element3D::build_runtimes(const torch::Tensor &p_nodes, const int64_t p_offset)
    {
        this->_build_runtimes(p_nodes.device(), [&](torch::Device device)
        {
            return Element3DRuntime(*this, p_nodes.to(device), p_offset);
        });
    }
    Element3DRuntime::Element3DRuntime(const Element3D &p_element, const torch::Tensor &p_nodes,
                                       const int64_t p_offset)
        : Element3DRuntime(p_element, p_nodes, p_offset, {})
    {
    }

    Element3DRuntime::Element3DRuntime(const Element3D &p_element, const torch::Tensor &p_nodes,
                                       std::shared_ptr<const MaterialsBaseRuntime> &p_material)
        : Element3DRuntime(p_element, p_nodes, 0, p_material)
    {
        p_material = this->m_material_runtime;
    }

    Element3DRuntime::Element3DRuntime(const Element3D &p_element, const torch::Tensor &p_nodes,
                                       const int64_t p_offset, std::shared_ptr<const MaterialsBaseRuntime> p_material)
        : m_material_runtime(std::move(p_material))
    {
        const auto &definition = p_element.get_definition();
        const auto &rule = p_element.quadrature();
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
        this->m_quadrature = {derivatives, weights};
        this->m_jacobian = jacobian;
        this->m_indices = indices;
        this->m_tangent_indices = ForceAndTangent::coo_indices(indices.flatten(1));
        this->m_gradients = torch::einsum("qaj,eqji->eqai", {derivatives, torch::linalg_inv(jacobian)});
        this->m_weights = det * weights;
        this->m_device = p_nodes.device();
        if (!this->m_material_runtime)
        {
            if (const auto linear = std::dynamic_pointer_cast<const LinearElastic>(definition.m_material))
            {
                this->m_material_runtime = std::make_shared<LinearElasticRuntime>(linear->get_parameters(), this->m_device);
            }
            else if (const auto neo = std::dynamic_pointer_cast<const NeoHookean>(definition.m_material))
            {
                this->m_material_runtime = std::make_shared<NeoHookeanRuntime>(neo->get_parameters(), this->m_device);
            }
            else
            {
                TORCH_CHECK(false, "Unsupported constitutive model for a solid element.");
            }
        }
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
        return (runtime.m_material_runtime->strain_energy_density_C3(this->_deformation(p_rgc)) * runtime.m_weights)
            .sum();
    }
    ForceAndTangent Element3DRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto &runtime = *this;
        const auto [stress, constitutive_tangent] =
            runtime.m_material_runtime->material_Constitutive_C3(this->_deformation(p_rgc), p_tangent);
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
