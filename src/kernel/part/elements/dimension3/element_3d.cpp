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
    SolidElementRuntime::SolidElementRuntime(const SolidElement &p_element, const torch::Tensor &p_nodes,
                                       const int64_t p_offset, std::shared_ptr<const MaterialsBaseRuntime> p_material)
        : m_material_runtime(std::move(p_material))
    {
        const auto &definition = p_element.get_definition();
        const auto &rule = p_element.quadrature();
        TORCH_CHECK(this->m_material_runtime, "Invalid solid element material.");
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

    }

    int64_t SolidElementRuntime::get_num_elements() const
    {
        return this->m_indices.size(0);
    }

    int64_t SolidElementRuntime::get_num_nodes_per_element() const
    {
        return this->m_indices.size(1);
    }

    torch::Tensor SolidElementRuntime::get_jacobian() const
    {
        const at::AutoGradMode guard(true);
        return this->m_jacobian.clone();
    }

    torch::Tensor SolidElementRuntime::get_gradients() const
    {
        const at::AutoGradMode guard(true);
        return this->m_gradients.clone();
    }

    torch::Tensor SolidElementRuntime::get_weights() const
    {
        const at::AutoGradMode guard(true);
        return this->m_weights.clone();
    }

    void SolidElementRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        p_mask.index_fill_(0, this->m_indices.flatten(), true);
    }

    torch::Tensor SolidElementRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto &runtime = *this;
        return (runtime.m_material_runtime->strain_energy_density_C3(this->_deformation(p_rgc)) * runtime.m_weights)
            .sum();
    }

    ForceContribution SolidElementRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }

    ForceAndTangent SolidElementRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }

    torch::Tensor SolidElementRuntime::_deformation(const torch::Tensor &p_rgc) const
    {
        const auto &runtime = *this;
        const auto u = p_rgc.index({runtime.m_indices});
        return torch::eye(3, u.options()) + torch::einsum("eai,eqaj->eqij", {u, runtime.m_gradients});
    }

    ForceAndTangent SolidElementRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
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

    std::span<const std::span<const int64_t>> SolidElement::get_surface_nodes() const
    {
        throw std::logic_error("A concrete solid type must supply its Abaqus face topology.");
    }

    void SolidElement::bind_parents()
    {
        this->get_material().bind_parent(this->weak_from_this());
    }

    SolidElement::SolidElement(const ElementDefinition &p_definition)
    {
        TORCH_CHECK(p_definition.m_material_def, "A solid element requires a material definition.");
        this->m_material = p_definition.m_material_def->create_component();
    }

    SolidQuadrature SolidElement::make_rule(const std::span<const double> p_derivatives,
                                         const int64_t p_node_count, const std::span<const double> p_weights)
    {
        const auto derivatives =
            torch::tensor(c10::ArrayRef<double>(p_derivatives.data(), p_derivatives.size()), torch::kDouble)
                .reshape({static_cast<int64_t>(p_weights.size()), p_node_count, 3});
        const auto weights =
            torch::tensor(c10::ArrayRef<double>(p_weights.data(), p_weights.size()), torch::kDouble);
        return {derivatives, weights};
    }

    std::shared_ptr<BaseElement> Element3DDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<Element3DDefinition>(*this);
        }
        return std::shared_ptr<Element3D>(new Element3D(std::move(definition)));
    }

    Element3DRuntime &Element3D::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const Element3DRuntime &Element3D::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const Element3DRuntime> Element3D::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    const SolidQuadrature &Element3D::quadrature() const
    {
        return this->m_rule;
    }

    std::shared_ptr<const BaseElementRuntime> Element3D::build_runtimes(const torch::Tensor &p_nodes,
                                                                        const int64_t p_offset)
    {
        auto material = this->get_material().build_runtimes(p_nodes.device());
        const auto runtime = std::make_shared<Runtime>(*this, p_nodes, p_offset, std::move(material));
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return runtime;
    }

    Element3D::Element3D(std::shared_ptr<const Element3DDefinition> p_definition)
        : SolidElement(*p_definition), m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
        const auto &quadrature = this->m_definiition->m_quadrature;
        this->m_rule = {quadrature.m_derivatives.defined() ? quadrature.m_derivatives.cpu() : torch::Tensor{},
                        quadrature.m_weights.defined() ? quadrature.m_weights.cpu() : torch::Tensor{}};
    }

    void Element3D::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected Element3DParameters.");
        this->set_parameters(*parameters);
    }
}  // namespace torchfea
