#include "weighted_material.h"

#include "part/elements/dimension3/element_3d.h"
#include "serialization/archive.h"

namespace torchfea::topology
{
    namespace
    {
        const bool registered = MaterialDefinition::register_type<
            WeightedMaterialDefinition>(); ///< Registers the WeightedMaterial definition.

        /// Broadcasts a physical density or material ratio over the solid's integration points.
        /// @param[in] p_values Full-block scalar, per-element or per-point input.
        /// @param[in] p_elements Number of element rows.
        /// @param[in] p_points Number of quadrature points per row.
        /// @param[in] p_device Device of the owning solid.
        /// @param[in] p_name Input name for diagnostics.
        /// @return Float64 field [element,q] in the unit interval.
        torch::Tensor point_values(const torch::Tensor &p_values, const int64_t p_elements, const int64_t p_points,
                                   const torch::Device p_device, const char *p_name)
        {
            TORCH_CHECK(p_values.defined() && p_values.is_floating_point() &&
                            (p_values.dim() == 0 || p_values.sizes() == c10::IntArrayRef({p_elements, 1}) ||
                             p_values.sizes() == c10::IntArrayRef({p_elements, p_points})),
                        p_name, " must be a floating scalar, [E,1] or [E,Q] for block shape [", p_elements, ",",
                        p_points, "].");
            const auto values = p_values.to(p_device, torch::kDouble);
            TORCH_CHECK(((values >= 0.) & (values <= 1.)).all().item<bool>(), p_name, " must be in [0,1].");
            return values.expand({p_elements, p_points});
        }
    } // namespace

    void WeightedMaterialDefinition::write_fields(archive::Writer &p_out) const
    {
        TORCH_CHECK(this->m_material_def, "Missing base material in WeightedMaterial.");
        p_out.tensor(this->m_parameters.m_material_ratio);
        this->m_material_def->serialize(p_out);
    }

    std::shared_ptr<const MaterialDefinition> WeightedMaterialDefinition::read_fields(archive::Reader &p_in)
    {
        WeightedMaterialParameters parameters(p_in.tensor());
        auto material = MaterialDefinition::deserialize(p_in);
        if (!material)
        {
            return {};
        }
        return std::make_shared<WeightedMaterialDefinition>(std::move(material), std::move(parameters));
    }

    std::shared_ptr<MaterialsBase> WeightedMaterialDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<WeightedMaterialDefinition>(*this);
        }
        return std::shared_ptr<WeightedMaterial>(new WeightedMaterial(std::move(definition)));
    }

    torch::Tensor WeightedMaterial::get_material_ratio() const
    {
        const at::AutoGradMode guard(true);
        return this->m_material_ratio.clone();
    }

    torch::Tensor WeightedMaterial::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        return this->m_material_ratio * this->m_material->strain_energy_density_C3(p_F);
    }

    std::pair<torch::Tensor, torch::Tensor> WeightedMaterial::material_Constitutive_C3(const torch::Tensor &p_F,
                                                                                       const bool p_tangent) const
    {
        const auto [stress, tangent] = this->m_material->material_Constitutive_C3(p_F, p_tangent);
        const auto scale = this->m_material_ratio.unsqueeze(-1).unsqueeze(-1);
        if (!p_tangent)
        {
            return {stress * scale, {}};
        }
        return {stress * scale, tangent * scale.unsqueeze(-1).unsqueeze(-1)};
    }

    void WeightedMaterial::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected WeightedMaterialParameters.");
        this->m_parameters = std::make_shared<Parameters>(*parameters);
    }

    torch::Tensor WeightedMaterial::get_volume_fraction(const torch::Tensor &p_density) const
    {
        const auto solid = std::dynamic_pointer_cast<const Element3D>(this->get_parent().lock());
        TORCH_CHECK(solid, "Volume fraction requires a live solid.");

        const at::AutoGradMode guard(true);
        auto weights = solid->m_weights;
        auto density = point_values(p_density, weights.size(0), weights.size(1), weights.device(), "Density");
        const auto region = solid->m_material_element_indices.find(this->_get_region_name());
        if (region != solid->m_material_element_indices.end())
        {
            weights = weights.index_select(0, region->second);
            density = density.index_select(0, region->second);
        }
        return (density * weights).sum() / weights.sum();
    }

    WeightedMaterial::WeightedMaterial(std::shared_ptr<const Definition> p_definition)
        : m_definition(std::move(p_definition)), m_parameters(_initial_parameters(this->m_definition->m_parameters))
    {
        TORCH_CHECK(this->m_definition->m_material_def, "Missing base material definition.");
        this->m_material = this->m_definition->m_material_def->create_component();
        TORCH_CHECK(this->m_material, "Missing base material.");
    }

    void WeightedMaterial::prepare()
    {
        this->m_material->prepare();
        const auto solid = std::dynamic_pointer_cast<const Element3D>(this->get_parent().lock());
        TORCH_CHECK(solid, "WeightedMaterial requires a solid block.");
        this->m_material_ratio = point_values(this->m_parameters->m_material_ratio, solid->get_num_elements(),
                                              solid->quadrature().m_weights.size(0), this->m_device, "Material ratio");
        const auto region = solid->m_material_element_indices.find(this->_get_region_name());
        if (region != solid->m_material_element_indices.end())
        {
            this->m_material_ratio = this->m_material_ratio.index_select(0, region->second);
        }
        TORCH_CHECK(this->m_material_ratio.numel(), "Empty design region.");
    }
} // namespace torchfea::topology
