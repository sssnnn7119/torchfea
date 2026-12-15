#include "part/elements/dimension3/element_3d.h"

#include "assembly/assembly.h"
#include "part/elements/materials/base.h"
#include "part/part.h"
#include "serialization/archive.h"

#include <c10/util/ArrayRef.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace torchfea
{
    namespace
    {
        /// Encodes the source mesh and its named constitutive contributions in a single field order.
        /// @param[in,out] p_out Destination record.
        /// @param[in] p_block Original block before order promotion.
        /// @param[in] p_solid Optional working block supplying edited coefficients.
        void write_solid(archive::Writer &p_out, const Element3DDefinition &p_block, const Element3D *p_solid)
        {
            p_out.integer(p_block.m_elems.size());
            for (const auto &row : p_block.m_elems)
            {
                p_out.indices(row);
            }
            p_out.named(p_block.get_materials(),
                        [&](const auto &name, const auto &material)
                        {
                            if (p_solid)
                            {
                                p_solid->get_material(name).get_input_definition()->serialize(p_out);
                            }
                            else
                            {
                                material.serialize(p_out);
                            }
                        });
            p_out.named_indices(p_block.get_material_element_indices());
            p_out.named(p_block.get_energies(),
                        [&](const auto &name, const auto &energy)
                        {
                            if (p_solid)
                            {
                                p_solid->get_energy(name).get_input_definition()->serialize(p_out);
                            }
                            else
                            {
                                energy.serialize(p_out);
                            }
                        });
        }
    }

    void Element3DDefinition::write_fields(archive::Writer &p_out) const
    {
        write_solid(p_out, *this, nullptr);
    }

    void Element3D::write_inputs(archive::Writer &p_out, const ElementDefinition &p_source) const
    {
        const auto record = p_out.begin_record(p_source.get_type());
        write_solid(p_out, static_cast<const Element3DDefinition &>(p_source), this);
    }

    bool Element3DDefinition::read_fields(archive::Reader &p_in)
    {
        TORCH_CHECK(this->m_elems.empty() && this->get_materials().empty() && this->m_energies_def.empty(),
                    "A solid archive requires an empty block.");
        for (auto n = p_in.count(); n; --n)
        {
            this->m_elems.emplace_back(p_in.indices());
        }
        std::map<std::string, std::shared_ptr<const MaterialDefinition>> materials;
        std::map<std::string, std::vector<int64_t>> regions;
        if (!p_in.named(materials))
        {
            return false;
        }
        p_in.named_indices(regions);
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
        return p_in.named(this->m_energies_def);
    }

    void Element3D::shallow_copy(Element3D &p_copy, const torch::Device p_device) const
    {
        p_copy.m_device = p_device;
        p_copy.m_local_rgc_indices = this->m_local_rgc_indices;
        for (const auto &[name, material] : this->m_materials)
        {
            p_copy.m_materials.emplace(name, material->shallow_copy(p_device));
        }
        for (const auto &[name, energy] : this->m_energies)
        {
            p_copy.m_energies.emplace(name, energy->shallow_copy(p_device));
        }
        if (!this->m_jacobian.defined())
        {
            return;
        }
        if (this->m_shape.defined())
        {
            p_copy.m_shape = this->m_shape.to(p_device);
        }
        for (const auto &[name, rows] : this->m_material_element_indices)
        {
            p_copy.m_material_element_indices.emplace(name, rows.to(p_device));
        }
        p_copy.m_jacobian = this->m_jacobian.to(p_device);
        p_copy.m_force_indices = this->m_force_indices.to(p_device);
        p_copy.m_tangent_indices = this->m_tangent_indices.to(p_device);
        p_copy.m_index_matrix_coalesce = this->m_index_matrix_coalesce.to(p_device);
        p_copy.m_gradients = this->m_gradients.to(p_device);
        p_copy.m_weights = this->m_weights.to(p_device);
    }

    void Element3D::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        Part::set_node_dofs(this->get_definition().m_elems, p_mask);
    }

    void Element3D::prepare()
    {
        const auto part = this->get_parent().lock();
        TORCH_CHECK(part, "The element requires its parent part.");
        this->m_force_indices = BaseElement::index_tensor(*this->m_local_rgc_indices);
        this->m_material_element_indices.clear();
        for (const auto &[name, rows] : this->get_definition().get_material_element_indices())
        {
            this->m_material_element_indices.emplace(name, torch::tensor(rows, torch::kLong));
        }
        for (const auto &[name, material] : this->m_materials)
        {
            material->prepare();
        }
        const auto &reference_nodes = part->m_nodes;
        const auto &rule = this->quadrature();
        const auto nodes = torch::floor_divide(this->m_force_indices.select(2, 0), 3);
        const auto element_nodes =
            reference_nodes.index_select(0, nodes.flatten()).view({nodes.size(0), nodes.size(1), 3});
        const auto derivatives = rule.m_derivatives.to(reference_nodes);
        const auto weights = rule.m_weights.to(reference_nodes);
        const auto jacobian = torch::einsum("eai,qaj->eqij", {element_nodes, derivatives});
        const auto det = torch::linalg_det(jacobian);
        TORCH_CHECK(det.gt(0).all().item<bool>(), "Nonpositive reference volume in solid element.");
        this->m_shape = rule.m_shape.defined() ? rule.m_shape.to(reference_nodes) : torch::Tensor{};
        this->m_jacobian = jacobian;
        std::tie(this->m_tangent_indices, this->m_index_matrix_coalesce) =
            ForceAndTangent::coo_indices({nodes}, reference_nodes.size(0), 0);
        this->m_gradients = torch::einsum("qaj,eqji->eqai", {derivatives, torch::linalg_inv(jacobian)});
        this->m_weights = det * weights;
        for (const auto &[name, energy] : this->m_energies)
        {
            energy->prepare();
        }
    }

    torch::Tensor Element3D::get_jacobian() const
    {
        const at::AutoGradMode guard(true);
        return this->m_jacobian.clone();
    }

    torch::Tensor Element3D::get_gradients() const
    {
        const at::AutoGradMode guard(true);
        return this->m_gradients.clone();
    }

    torch::Tensor Element3D::get_shape_hessians() const
    {
        const auto part = this->get_parent().lock();
        const auto &hessians = this->quadrature().m_natural_hessians;
        TORCH_CHECK(part && this->m_jacobian.defined() && hessians.defined(),
                    "Shape Hessians require initialized solid geometry and second derivatives.");
        const auto natural = hessians.to(this->m_gradients);
        const auto nodes = part->m_nodes.flatten().index({this->m_force_indices});
        // Subtract the curvature of the isoparametric mapping before transforming both indices.
        const auto curvature = torch::einsum("ebi,qbrs->eqirs", {nodes, natural});
        const auto corrected = natural - torch::einsum("eqai,eqirs->eqars", {this->m_gradients, curvature});
        const auto inverse = torch::linalg_inv(this->m_jacobian).unsqueeze(2);
        return inverse.transpose(-1, -2).matmul(corrected).matmul(inverse);
    }

    std::pair<torch::Tensor, torch::Tensor> Element3D::get_nodal_volumes() const
    {
        TORCH_CHECK(this->m_shape.defined(), "Body force requires volume shape functions.");
        const auto local = this->m_force_indices.select(2, 0).flatten();
        const auto [first, inverse, counts] = torch::_unique2(local, true, true, false);
        const auto weights = this->m_weights.matmul(this->m_shape).flatten();
        const auto volumes = weights.new_zeros({first.numel()}).index_add_(0, inverse, weights);
        return {torch::floor_divide(first, 3), volumes};
    }

    torch::Tensor Element3D::get_weights() const
    {
        const at::AutoGradMode guard(true);
        return this->m_weights.clone();
    }

    torch::Tensor Element3D::get_gaussian_points() const
    {
        const auto part = this->get_parent().lock();
        TORCH_CHECK(part, "The element requires its parent part.");
        const auto assembly = part->get_parent().lock();
        const bool prepared = assembly && assembly->is_prepared();
        const auto nodes = prepared ? part->m_nodes : part->get_reference_nodes();
        const auto &shape = prepared ? this->m_shape : this->quadrature().m_shape;
        const auto indices = prepared ? this->m_force_indices : BaseElement::index_tensor(*this->m_local_rgc_indices);
        TORCH_CHECK(shape.defined(), "No interpolation values for this element.");
        return torch::einsum("qa,eai->eqi", {shape.to(nodes), nodes.flatten().index({indices})});
    }

    torch::Tensor Element3D::get_shape_functions() const
    {
        TORCH_CHECK(this->m_shape.defined(), "No interpolation values for this element.");
        return this->m_shape.clone();
    }

    torch::Tensor Element3D::_material_energy_density(const torch::Tensor &p_u) const
    {
        if (this->m_materials.empty())
        {
            return torch::zeros_like(this->m_weights);
        }
        const auto F = this->_deformation_gradient(p_u);
        torch::Tensor energy;
        for (const auto &[name, material] : this->m_materials)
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

    torch::Tensor Element3D::get_first_piola_stress(const torch::Tensor &p_displacement) const
    {
        return this->get_first_piola_stress_from_gradient(this->get_deformation_gradient(p_displacement));
    }

    torch::Tensor Element3D::get_first_piola_stress_from_gradient(const torch::Tensor &p_F) const
    {
        return this->m_materials.empty() ? torch::zeros_like(p_F) : this->_constitutive(p_F, false).first;
    }

    torch::Tensor Element3D::get_potential_energy(const torch::Tensor &p_rgc) const
    {
        const auto u = this->_local_displacement(p_rgc);
        auto energy = this->m_materials.empty() ? p_rgc.new_zeros({})
                                                : (this->_material_energy_density(u) * this->m_weights).sum();
        for (const auto &[name, term] : this->m_energies)
        {
            const auto contribution = term->get_potential_energy(u);
            TORCH_CHECK(contribution.defined() && contribution.dim() == 0, "Expected a scalar energy: ", name);
            energy = energy + contribution;
        }
        return energy;
    }

    torch::Tensor Element3D::_local_displacement(const torch::Tensor &p_displacement) const
    {
        const auto part = this->get_parent().lock();
        TORCH_CHECK(part && (p_displacement.dim() == 1 || p_displacement.sizes() == part->m_nodes.sizes()) &&
                        p_displacement.numel() == part->m_nodes.numel() && p_displacement.device() == this->m_device &&
                        p_displacement.scalar_type() == torch::kDouble,
                    "Expected part-local float64 displacements [3*nodes] or [nodes,3] on the element device.");
        return p_displacement.flatten().index({this->m_force_indices});
    }

    torch::Tensor Element3D::_deformation_gradient(const torch::Tensor &p_u) const
    {
        return torch::eye(3, p_u.options()) + torch::einsum("eai,eqaj->eqij", {p_u, this->m_gradients});
    }

    std::pair<torch::Tensor, torch::Tensor> Element3D::_constitutive(const torch::Tensor &p_F,
                                                                     const bool p_tangent) const
    {
        torch::Tensor stress, constitutive_tangent;
        for (const auto &[name, material] : this->m_materials)
        {
            const auto region = this->m_material_element_indices.find(name);
            const bool full = region == this->m_material_element_indices.end();
            if (!full && !region->second.numel())
            {
                continue;
            }
            const auto [s, C] =
                material->material_Constitutive_C3(full ? p_F : p_F.index_select(0, region->second), p_tangent);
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
                    shape[0] = p_F.size(0);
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

    ForceAndTangent Element3D::_evaluate(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        const auto u = this->_local_displacement(p_rgc);
        torch::Tensor force, blocks;
        if (!this->m_materials.empty())
        {
            const auto [stress, tangent] = this->_constitutive(this->_deformation_gradient(u), p_tangent);
            const auto &gradients = this->m_gradients;
            force = torch::einsum("eqij,eqaj,eq->eai", {stress, gradients, this->m_weights});
            if (p_tangent)
            {
                blocks = torch::einsum("eqaj,eqijkl,eqbl,eq->eabik", {gradients, tangent, gradients, this->m_weights});
            }
        }
        for (const auto &[name, term] : this->m_energies)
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
            material->m_region_name = name;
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

    Element3D::Element3D(const Element3DDefinition &p_definition, const int64_t p_node_count)
    {
        ElementDofs dofs;
        dofs.m_shape = {static_cast<int64_t>(p_definition.m_elems.size()), p_node_count, 3};
        dofs.m_indices.reserve(p_definition.m_elems.size() * p_node_count * 3);
        for (const auto &element : p_definition.m_elems)
        {
            TORCH_CHECK(element.size() == static_cast<std::size_t>(p_node_count),
                        "Solid connectivity row width must match the element type.");
            for (const auto node : element)
            {
                TORCH_CHECK(node >= 0 && node <= (std::numeric_limits<int64_t>::max() - 2) / 3,
                            "Solid node index is outside the local coordinate range.");
                const auto first = 3 * node;
                dofs.m_indices.insert(dofs.m_indices.end(), {first, first + 1, first + 2});
            }
        }
        this->m_local_rgc_indices = std::make_shared<const ElementDofs>(std::move(dofs));
        TORCH_CHECK(!p_definition.get_materials().empty() || !p_definition.get_energies().empty(),
                    "A solid element requires a material or an element energy.");
        for (const auto &[name, definition] : p_definition.get_energies())
        {
            auto energy = definition->create_component();
            TORCH_CHECK(energy, "Missing element energy: ", name);
            this->m_energies.emplace(name, std::move(energy));
        }
        const auto &regions = p_definition.get_material_element_indices();
        // A full-block material already covers every element. Restricted rows are sorted by add_material().
        const bool all_restricted = !regions.empty() && regions.size() == p_definition.get_materials().size();
        std::vector<bool> covered(all_restricted ? p_definition.m_elems.size() : 0);
        for (const auto &[name, rows] : regions)
        {
            TORCH_CHECK(rows.empty() || static_cast<size_t>(rows.back()) < p_definition.m_elems.size(),
                        "Invalid material row: ", name);
            if (all_restricted)
            {
                for (const auto row : rows)
                {
                    covered[row] = true;
                }
            }
        }
        TORCH_CHECK(std::find(covered.begin(), covered.end(), false) == covered.end(),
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
                                         const std::span<const double> p_hessians, const int64_t p_node_count,
                                         const std::span<const double> p_weights)
    {
        const auto shape = torch::tensor(c10::ArrayRef<double>(p_shape.data(), p_shape.size()), torch::kDouble)
                               .reshape({static_cast<int64_t>(p_weights.size()), p_node_count, 4});
        const auto weights = torch::tensor(c10::ArrayRef<double>(p_weights.data(), p_weights.size()), torch::kDouble);
        const auto hessians = torch::tensor(c10::ArrayRef<double>(p_hessians.data(), p_hessians.size()), torch::kDouble)
                                  .reshape({static_cast<int64_t>(p_weights.size()), p_node_count, 3, 3});
        return {shape.slice(2, 1).contiguous(), weights, shape.select(2, 0).contiguous(), hessians};
    }
} // namespace torchfea
