#include "weighted_material.h"

#include "part/elements/dimension3/element_3d.h"
#include "serialization/definition.h"

namespace torchfea::topology
{
    namespace
    {
        const bool registered = archive::registry().m_materials.add<WeightedMaterialDefinition>("WeightedMaterial");

        inline torch::Tensor point_values(const torch::Tensor &p_values, const int64_t p_elements,
                                          const int64_t p_points, const torch::Device p_device, const char *p_name)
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

    void WeightedMaterialDefinition::serialize(archive::Writer &p_out) const
    {
        TORCH_CHECK(this->m_material_def, "Missing base material in WeightedMaterial.");
        p_out.tensor(this->m_parameters.m_material_ratio);
        archive::registry().m_materials.write(p_out, *this->m_material_def);
    }

    std::shared_ptr<const MaterialDefinition> WeightedMaterialDefinition::deserialize(archive::Reader &p_in)
    {
        WeightedMaterialParameters parameters(p_in.tensor());
        return std::make_shared<WeightedMaterialDefinition>(
            archive::registry().m_materials.read(p_in), std::move(parameters));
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

    torch::Tensor WeightedMaterialRuntime::get_material_ratio() const
    {
        const at::AutoGradMode guard(true);
        return this->m_material_ratio.clone();
    }

    torch::Tensor WeightedMaterialRuntime::strain_energy_density_C3(const torch::Tensor &p_F) const
    {
        return this->m_material_ratio * this->m_material_runtime->strain_energy_density_C3(p_F);
    }

    std::pair<torch::Tensor, torch::Tensor> WeightedMaterialRuntime::material_Constitutive_C3(
        const torch::Tensor &p_F, const bool p_tangent) const
    {
        const auto [stress, tangent] = this->m_material_runtime->material_Constitutive_C3(p_F, p_tangent);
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
        this->m_parameters = parameters->clone();
    }

    torch::Tensor WeightedMaterial::get_volume_fraction(const torch::Tensor &p_density,
                                                        const torch::Device p_device) const
    {
        const auto solid = std::dynamic_pointer_cast<const Element3D>(this->get_parent().lock());
        TORCH_CHECK(solid, "Volume fraction requires a live solid.");
        const auto &runtime = this->get_runtime(p_device);
        const auto &weights = solid->get_runtime(p_device).m_weights;
        const at::AutoGradMode guard(true);
        const auto density = point_values(p_density, weights.size(0), weights.size(1), weights.device(), "Density");
        const auto &rows = runtime.m_rows;
        const auto region = rows.defined() ? weights.index_select(0, rows) : weights;
        const auto rho = rows.defined() ? density.index_select(0, rows) : density;
        return (rho * region).sum() / region.sum();
    }

    WeightedMaterialRuntime &WeightedMaterial::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const WeightedMaterialRuntime &WeightedMaterial::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const WeightedMaterialRuntime> WeightedMaterial::get_shared_runtime(
        const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    void WeightedMaterial::clear_runtimes()
    {
        this->m_runtimes.clear();
        this->m_material->clear_runtimes();
    }

    WeightedMaterial::WeightedMaterial(std::shared_ptr<const Definition> p_definition)
        : m_definiition(std::move(p_definition)), m_parameters(this->m_definiition->m_parameters.detached())
    {
        TORCH_CHECK(this->m_definiition->m_material_def, "Missing base material definition.");
        this->m_material = this->m_definiition->m_material_def->create_component();
        TORCH_CHECK(this->m_material, "Missing base material.");
    }

    std::shared_ptr<const MaterialsBaseRuntime> WeightedMaterial::create_runtime(const torch::Device p_device)
    {
        const auto solid = std::dynamic_pointer_cast<const Element3D>(this->get_parent().lock());
        TORCH_CHECK(solid, "WeightedMaterial requires a solid block.");
        const auto &definition = solid->get_definition();
        const auto runtime = std::make_shared<Runtime>();
        runtime->m_device = p_device;
        runtime->m_material_ratio = point_values(this->m_parameters.m_material_ratio, definition.m_elems.size(),
                                                 solid->quadrature().m_weights.size(0), p_device, "Material ratio");
        // Material rows are sorted and deduplicated by ElementDefinition::add_material.
        for (const auto &[name, rows] : definition.get_material_element_indices())
        {
            const auto *owner = dynamic_cast<const WeightedMaterial *>(&solid->get_material(name));
            while (owner && owner != this)
            {
                owner = dynamic_cast<const WeightedMaterial *>(&owner->get_material());
            }
            if (owner == this)
            {
                runtime->m_rows = torch::tensor(rows, torch::kLong).to(p_device);
                runtime->m_material_ratio = runtime->m_material_ratio.index_select(0, runtime->m_rows);
                break;
            }
        }
        TORCH_CHECK(runtime->m_material_ratio.numel(), "Empty design region.");
        runtime->m_material_runtime = this->_create_child_runtime(*this->m_material, p_device);
        TORCH_CHECK(runtime->m_material_runtime && runtime->m_material_runtime->get_device() == p_device,
                    "Invalid base material runtime.");
        this->m_runtimes.insert_or_assign(p_device, runtime);
        return runtime;
    }
} // namespace torchfea::topology
