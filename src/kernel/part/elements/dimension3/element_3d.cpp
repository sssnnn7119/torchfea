#include "part/elements/dimension3/element_3d.h"

#include "part/elements/materials/base.h"
#include "part/part.h"
#include "serialization/definition.h"

#include <c10/util/ArrayRef.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace torchfea
{
    void Element3DDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.integer(this->m_elems.size());
        for (const auto &row : this->m_elems)
        {
            p_out.indices(row);
        }
        const auto &types = archive::registry();
        p_out.named(this->get_materials(), [&](const auto &p_material)
        {
            types.m_materials.write(p_out, *p_material);
        });
        p_out.named(this->get_material_element_indices(), [&](const auto &p_rows) { p_out.indices(p_rows); });
        p_out.named(this->m_energies_def, [&](const auto &p_energy) { types.m_energies.write(p_out, *p_energy); });
    }

    void Element3DDefinition::deserialize(archive::Reader &p_in)
    {
        TORCH_CHECK(this->m_elems.empty() && this->get_materials().empty() && this->m_energies_def.empty(),
                    "A solid archive requires an empty block.");
        for (auto n = p_in.count(); n; --n)
        {
            this->m_elems.emplace_back(p_in.indices());
        }
        const auto &types = archive::registry();
        std::map<std::string, std::shared_ptr<const MaterialDefinition>> materials;
        std::map<std::string, std::vector<int64_t>> regions;
        p_in.named(materials, [&] { return types.m_materials.read(p_in); });
        p_in.named(regions, [&] { return p_in.indices(); });
        for (auto &[key, material] : materials)
        {
            auto region = regions.extract(key);
            if (region.empty())
            {
                this->add_material(std::move(material), key);
            }
            else
            {
                this->add_material(std::move(material), key, std::move(region.mapped()));
            }
        }
        TORCH_CHECK(regions.empty(), "Unknown material in archived selection.");
        p_in.named(this->m_energies_def, [&] { return types.m_energies.read(p_in); });
    }

    namespace
    {
        torch::Tensor connectivity(const ElementDefinition &p_definition, const SolidQuadrature &p_rule,
                                   const torch::Tensor &p_nodes)
        {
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
            return torch::tensor(connectivity, torch::TensorOptions().dtype(torch::kLong).device(p_nodes.device()))
                .reshape({element_count, node_count});
        }
    }  // namespace

    Element3DRuntime::Element3DRuntime(std::shared_ptr<const Element3DDefinition> p_definition,
                                       const torch::Tensor &p_nodes,
                                       const SolidQuadrature &p_rule)
        : m_quadrature(p_rule), m_element_def(std::move(p_definition)), m_reference_nodes(p_nodes)
    {
        TORCH_CHECK(this->m_element_def, "Missing solid topology.");
        this->m_device = p_nodes.device();
        for (const auto &[name, rows] : this->m_element_def->get_material_element_indices())
        {
            this->m_material_element_indices.emplace(name, torch::tensor(rows, torch::kLong).to(this->m_device));
        }
    }

    void Element3DRuntime::set_required_DoFs(torch::Tensor &p_mask) const
    {
        PartRuntime::set_node_dofs(this->m_element_def->m_elems, p_mask);
    }

    void Element3DRuntime::initialize()
    {
        const auto &reference_nodes = this->m_reference_nodes;
        const auto &rule = this->m_quadrature;
        const auto nodes = connectivity(*this->m_element_def, rule, reference_nodes);
        const auto element_nodes =
            reference_nodes.index_select(0, nodes.flatten()).view({nodes.size(0), nodes.size(1), 3});
        const auto derivatives = rule.m_derivatives.to(reference_nodes);
        const auto weights = rule.m_weights.to(reference_nodes);
        const auto jacobian = torch::einsum("eai,qaj->eqij", {element_nodes, derivatives});
        const auto det = torch::linalg_det(jacobian);
        TORCH_CHECK(det.gt(0).all().item<bool>(), "Nonpositive reference volume in solid element.");
        const auto indices = nodes.unsqueeze(-1) * 3 + torch::arange(3, nodes.options());
        this->m_quadrature = {derivatives, weights,
                              rule.m_shape.defined() ? rule.m_shape.to(reference_nodes) : torch::Tensor{},
                              rule.m_natural_hessians};
        this->m_jacobian = jacobian;
        this->m_force_indices = indices;
        std::tie(this->m_tangent_indices, this->m_index_matrix_coalesce) =
            ForceAndTangent::coo_indices({nodes}, reference_nodes.size(0), 0);
        this->m_gradients = torch::einsum("qaj,eqji->eqai", {derivatives, torch::linalg_inv(jacobian)});
        this->m_weights = det * weights;
        for (const auto &[name, energy] : this->m_energies_runtime)
        {
            energy->initialize();
        }
    }

    int64_t Element3DRuntime::get_num_elements() const
    {
        return this->m_force_indices.size(0);
    }

    int64_t Element3DRuntime::get_num_nodes_per_element() const
    {
        return this->m_force_indices.size(1);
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

    torch::Tensor Element3DRuntime::get_shape_hessians() const
    {
        TORCH_CHECK(this->m_jacobian.defined() && this->m_quadrature.m_natural_hessians.defined(),
                    "Shape Hessians require initialized solid geometry and second derivatives.");
        const auto natural = this->m_quadrature.m_natural_hessians.to(this->m_gradients);
        const auto nodes = this->m_reference_nodes.flatten().index({this->m_force_indices});
        // Subtract the curvature of the isoparametric mapping before transforming both indices.
        const auto curvature = torch::einsum("ebi,qbrs->eqirs", {nodes, natural});
        const auto corrected = natural - torch::einsum("eqai,eqirs->eqars", {this->m_gradients, curvature});
        const auto inverse = torch::linalg_inv(this->m_jacobian).unsqueeze(2);
        return inverse.transpose(-1, -2).matmul(corrected).matmul(inverse);
    }

    const ElementEnergyRuntime &Element3DRuntime::get_energy(const std::string &p_name) const
    {
        return *this->m_energies_runtime.at(p_name);
    }

    torch::Tensor Element3DRuntime::get_weights() const
    {
        const at::AutoGradMode guard(true);
        return this->m_weights.clone();
    }

    Element3DRuntime &Element3D::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const Element3DRuntime &Element3D::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const Element3DRuntime> Element3D::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    torch::Tensor Element3D::get_gaussian_points() const
    {
        const auto part = this->get_parent().lock();
        TORCH_CHECK(part, "The element requires its parent part.");
        const auto nodes = part->get_reference_mesh(torch::kCPU).first;
        const auto &rule = this->quadrature();
        TORCH_CHECK(rule.m_shape.defined(), "No interpolation values for this element.");
        const auto rows = connectivity(this->get_definition(), rule, nodes);
        const auto element_nodes = nodes.index_select(0, rows.flatten()).view({rows.size(0), rows.size(1), 3});
        return torch::einsum("qa,eai->eqi", {rule.m_shape.to(nodes), element_nodes});
    }

    torch::Tensor Element3DRuntime::get_gaussian_points() const
    {
        TORCH_CHECK(this->m_quadrature.m_shape.defined(), "No interpolation values for this element.");
        const auto nodes = this->m_reference_nodes.flatten().index({this->m_force_indices});
        return torch::einsum("qa,eai->eqi", {this->m_quadrature.m_shape, nodes});
    }

    torch::Tensor Element3DRuntime::get_shape_functions() const
    {
        TORCH_CHECK(this->m_quadrature.m_shape.defined(), "No interpolation values for this element.");
        return this->m_quadrature.m_shape.clone();
    }

    torch::Tensor Element3DRuntime::get_strain_energy_density(const torch::Tensor &p_displacement) const
    {
        return this->_material_energy_density(this->_local_displacement(p_displacement));
    }

    torch::Tensor Element3DRuntime::_material_energy_density(const torch::Tensor &p_u) const
    {
        if (this->m_materials_runtime.empty())
        {
            return torch::zeros_like(this->m_weights);
        }
        const auto F = this->_deformation_gradient(p_u);
        torch::Tensor energy;
        for (const auto &[name, material] : this->m_materials_runtime)
        {
            const auto region = this->m_material_element_indices.find(name);
            if (region == this->m_material_element_indices.end())
            {
                const auto density = material->strain_energy_density_C3(F);
                energy = energy.defined() ? energy + density : density;
            }
            else if (region->second.numel())
            {
                const auto density = material->strain_energy_density_C3(F.index_select(0, region->second));
                if (!energy.defined())
                {
                    energy = torch::zeros_like(this->m_weights);
                }
                energy = energy.index_add(0, region->second, density);
            }
        }
        return energy;
    }

    torch::Tensor Element3DRuntime::get_first_piola_stress(const torch::Tensor &p_displacement) const
    {
        const auto u = this->_local_displacement(p_displacement);
        if (this->m_materials_runtime.empty())
        {
            return torch::zeros_like(this->m_jacobian);
        }
        return this->_constitutive(this->_deformation_gradient(u), false).first;
    }

    torch::Tensor Element3DRuntime::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto u = this->_local_displacement(p_rgc);
        auto energy = this->m_materials_runtime.empty() ? p_rgc.new_zeros({})
                                                       : (this->_material_energy_density(u) * this->m_weights).sum();
        for (const auto &[name, term] : this->m_energies_runtime)
        {
            const auto contribution = term->get_potential_energy(u);
            TORCH_CHECK(contribution.defined() && contribution.dim() == 0, "Expected a scalar energy: ", name);
            energy = energy + contribution;
        }
        return energy;
    }

    ForceContribution Element3DRuntime::get_force(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, false).m_force;
    }

    ForceAndTangent Element3DRuntime::get_force_and_tangent(const torch::Tensor &p_rgc) const
    {
        return this->_evaluate(p_rgc, true);
    }

    torch::Tensor Element3DRuntime::get_deformation_gradient(const torch::Tensor &p_displacement) const
    {
        return this->_deformation_gradient(this->_local_displacement(p_displacement));
    }

    torch::Tensor Element3DRuntime::_local_displacement(const torch::Tensor &p_displacement) const
    {
        TORCH_CHECK((p_displacement.dim() == 1 || p_displacement.sizes() == this->m_reference_nodes.sizes()) &&
                        p_displacement.numel() == this->m_reference_nodes.numel() &&
                        p_displacement.device() == this->m_device && p_displacement.scalar_type() == torch::kDouble,
                    "Expected part-local float64 displacements [3*nodes] or [nodes,3] on the runtime device.");
        return p_displacement.flatten().index({this->m_force_indices});
    }

    torch::Tensor Element3DRuntime::_deformation_gradient(const torch::Tensor &p_u) const
    {
        return torch::eye(3, p_u.options()) + torch::einsum("eai,eqaj->eqij", {p_u, this->m_gradients});
    }

    std::pair<torch::Tensor, torch::Tensor> Element3DRuntime::_constitutive(const torch::Tensor &p_F,
                                                                          const bool p_tangent) const
    {
        const auto &F = p_F;
        torch::Tensor stress, constitutive_tangent;
        for (const auto &[name, material] : this->m_materials_runtime)
        {
            const auto region = this->m_material_element_indices.find(name);
            const bool full = region == this->m_material_element_indices.end();
            if (!full && !region->second.numel())
            {
                continue;
            }
            const auto [s, C] = material->material_Constitutive_C3(
                full ? F : F.index_select(0, region->second), p_tangent);
            // Preserve every overlapping contribution and its gradient. The single-law path allocates no scatter.
            const auto accumulate = [&](torch::Tensor &p_total, const torch::Tensor &p_value)
            {
                if (full)
                {
                    p_total = p_total.defined() ? p_total + p_value : p_value;
                    return;
                }
                if (!p_total.defined())
                {
                    auto shape = p_value.sizes().vec();
                    shape[0] = F.size(0);
                    p_total = p_value.new_zeros(shape);
                }
                p_total = p_total.index_add(0, region->second, p_value);
            };
            accumulate(stress, s);
            if (p_tangent)
            {
                accumulate(constitutive_tangent, C);
            }
        }
        return {stress, constitutive_tangent};
    }

    ForceAndTangent Element3DRuntime::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto u = this->_local_displacement(p_rgc);
        torch::Tensor force, blocks;
        if (!this->m_materials_runtime.empty())
        {
            const auto [stress, tangent] = this->_constitutive(this->_deformation_gradient(u), p_tangent);
            const auto &gradients = this->m_gradients;
            force = torch::einsum("eqij,eqaj,eq->eai", {stress, gradients, this->m_weights});
            if (p_tangent)
            {
                blocks = torch::einsum("eqaj,eqijkl,eqbl,eq->eabik",
                                       {gradients, tangent, gradients, this->m_weights});
            }
        }
        for (const auto &[name, term] : this->m_energies_runtime)
        {
            const auto [local_force, local_blocks] = term->get_force_and_tangent(u, p_tangent);
            TORCH_CHECK(local_force.sizes() == u.sizes(), "Invalid local force shape for energy: ", name);
            force = force.defined() ? force + local_force : local_force;
            if (p_tangent)
            {
                TORCH_CHECK(local_blocks.sizes() == c10::IntArrayRef({u.size(0), u.size(1), u.size(1), 3, 3}),
                            "Invalid local tangent shape for energy: ", name);
                blocks = blocks.defined() ? blocks + local_blocks : local_blocks;
            }
        }
        force = force.flatten();
        if (!p_tangent)
        {
            return {{this->m_force_indices.flatten(), force}, {}, {}};
        }

        // Merge adjacent contributions before rotating the instance.
        const auto values = blocks.new_zeros({this->m_tangent_indices.size(1) / 9, 9})
                                .index_add_(0, this->m_index_matrix_coalesce, blocks.reshape({-1, 9}));
        return {{this->m_force_indices.flatten(), force}, this->m_tangent_indices, values.flatten()};
    }

    void Element3D::bind_parent(std::weak_ptr<const Part> p_parent)
    {
        this->BaseElement::bind_parent(std::move(p_parent));
        for (const auto &[name, energy] : this->m_energies)
        {
            energy->m_parent = std::static_pointer_cast<Element3D>(this->shared_from_this());
        }
        for (const auto &[name, material] : this->m_materials)
        {
            material->bind_parent(this->weak_from_this());
        }
    }

    MaterialsBase &Element3D::get_material(const std::string &p_name)
    {
        TORCH_CHECK(!p_name.empty() || this->m_materials.size() == 1, "Specify a material name.");
        return *(p_name.empty() ? this->m_materials.begin()->second : this->m_materials.at(p_name));
    }

    const MaterialsBase &Element3D::get_material(const std::string &p_name) const
    {
        TORCH_CHECK(!p_name.empty() || this->m_materials.size() == 1, "Specify a material name.");
        return *(p_name.empty() ? this->m_materials.begin()->second : this->m_materials.at(p_name));
    }

    ElementEnergy &Element3D::get_energy(const std::string &p_name)
    {
        return *this->m_energies.at(p_name);
    }

    const ElementEnergy &Element3D::get_energy(const std::string &p_name) const
    {
        return *this->m_energies.at(p_name);
    }

    std::shared_ptr<BaseElementRuntime> Element3D::create_runtime(const torch::Tensor &p_nodes)
    {
        const auto device = p_nodes.device();
        const auto runtime = this->_make_runtime(p_nodes);
        TORCH_CHECK(runtime && runtime->get_device() == device, "Invalid solid runtime.");
        for (const auto &[name, material] : this->m_materials)
        {
            auto child = material->create_runtime(device);
            TORCH_CHECK(child && child->get_device() == device, "Invalid material runtime: ", name);
            runtime->m_materials_runtime.emplace(name, std::move(child));
        }
        for (const auto &[name, energy] : this->m_energies)
        {
            auto child = energy->create_runtime(device);
            TORCH_CHECK(child && child->get_device() == device, "Invalid energy runtime: ", name);
            child->m_parent = runtime;
            runtime->m_energies_runtime.emplace(name, std::move(child));
        }
        this->m_runtimes.insert_or_assign(device, runtime);
        return runtime;
    }

    void Element3D::clear_runtimes()
    {
        this->m_runtimes.clear();
        for (const auto &[name, energy] : this->m_energies)
        {
            energy->clear_runtimes();
        }
        for (const auto &[name, material] : this->m_materials)
        {
            material->clear_runtimes();
        }
    }

    Element3D::Element3D(const Element3DDefinition &p_definition)
    {
        TORCH_CHECK(!p_definition.get_materials().empty() || !p_definition.get_energies().empty(),
                    "A solid element requires a material or an element energy.");
        for (const auto &[name, definition] : p_definition.get_energies())
        {
            auto energy = definition->create_component();
            TORCH_CHECK(energy, "Missing element energy: ", name);
            this->m_energies.emplace(name, std::move(energy));
        }
        const auto &regions = p_definition.get_material_element_indices();
        std::vector<bool> covered;
        if (!regions.empty())
        {
            covered.resize(p_definition.m_elems.size(), false);
        }
        for (const auto &[name, rows] : regions)
        {
            TORCH_CHECK(p_definition.get_materials().contains(name), "Unknown material region: ", name);
            for (const auto row : rows)
            {
                TORCH_CHECK(row >= 0 && static_cast<size_t>(row) < covered.size(), "Invalid material row: ", name);
                covered[row] = true;
            }
        }
        TORCH_CHECK(regions.size() < p_definition.get_materials().size() ||
                    std::find(covered.begin(), covered.end(), false) == covered.end(),
                    "Some element rows have no material.");
        for (const auto &[name, definition] : p_definition.get_materials())
        {
            TORCH_CHECK(definition, "Missing material definition: ", name);
            auto material = definition->create_component();
            TORCH_CHECK(material, "Missing material component: ", name);
            this->m_materials.emplace(name, std::move(material));
        }
    }

    SolidQuadrature Element3D::make_rule(const std::span<const double> p_shape,
                                         const std::span<const double> p_hessians,
                                         const int64_t p_node_count, const std::span<const double> p_weights)
    {
        const auto shape =
            torch::tensor(c10::ArrayRef<double>(p_shape.data(), p_shape.size()), torch::kDouble)
                .reshape({static_cast<int64_t>(p_weights.size()), p_node_count, 4});
        const auto weights =
            torch::tensor(c10::ArrayRef<double>(p_weights.data(), p_weights.size()), torch::kDouble);
        const auto hessians =
            torch::tensor(c10::ArrayRef<double>(p_hessians.data(), p_hessians.size()), torch::kDouble)
                .reshape({static_cast<int64_t>(p_weights.size()), p_node_count, 3, 3});
        return {shape.slice(2, 1).contiguous(), weights, shape.select(2, 0).contiguous(), hessians};
    }
}  // namespace torchfea
