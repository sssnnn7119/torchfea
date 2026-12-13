#pragma once

#include "part/elements/materials/base.h"

#include <unordered_map>

namespace torchfea::topology
{
    class WeightedMaterial;

    /// Continuous inputs for WeightedMaterial.
    struct WeightedMaterialParameters final : MaterialParameters
    {
        using Model = WeightedMaterial; ///< Model accepting these inputs.

        torch::Tensor m_material_ratio; ///< Final constitutive multiplier in full block row order.

        /// @param[in] p_material_ratio Scalar, [E,1] or [E,Q] response ratio in [0,1].
        explicit WeightedMaterialParameters(const torch::Tensor &p_material_ratio)
            : m_material_ratio(_clone_tensor(p_material_ratio))
        {
        }

        /// @param[in] p_source Working parameters copied with their computation graph.
        WeightedMaterialParameters(const WeightedMaterialParameters &p_source)
            : WeightedMaterialParameters(p_source.m_material_ratio)
        {
        }

        /// Transfers ownership of all tensor handles.
        WeightedMaterialParameters(WeightedMaterialParameters &&) noexcept = default;

        /// @return Updated parameters owning the transferred tensors.
        WeightedMaterialParameters &operator=(WeightedMaterialParameters &&) noexcept = default;

        /// @param[in] p_source Working parameters copied with their computation graph.
        /// @return Updated independent parameter record.
        WeightedMaterialParameters &operator=(const WeightedMaterialParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// @return Independent initial inputs disconnected from the source graph.
        WeightedMaterialParameters detached() const
        {
            return WeightedMaterialParameters(_detach_tensor(this->m_material_ratio));
        }

        /// @return Independent working inputs retaining autograd history.
        WeightedMaterialParameters clone() const { return *this; }
    };

    /// Persistent configuration of WeightedMaterial.
    struct WeightedMaterialDefinition final : MaterialDefinition,
                                              std::enable_shared_from_this<WeightedMaterialDefinition>
    {
        using Model = WeightedMaterial; ///< Working model selected by this definition.

        std::shared_ptr<const MaterialDefinition> m_material_def; ///< Unweighted constitutive law.
        WeightedMaterialParameters m_parameters;                  ///< Initial weights for the full block.

        /// @tparam D Concrete material definition, retained without slicing.
        /// @param[in] p_material Base constitutive law.
        /// @param[in] p_parameters Weights in full block row order.
        template <class D>
            requires std::is_base_of_v<MaterialDefinition, D>
        WeightedMaterialDefinition(D p_material, WeightedMaterialParameters p_parameters)
            : WeightedMaterialDefinition(std::make_shared<D>(std::move(p_material)), std::move(p_parameters))
        {
        }

        /// @param[in] p_material Polymorphic base law restored from an archive.
        /// @param[in] p_parameters Final material ratios in full block row order.
        WeightedMaterialDefinition(std::shared_ptr<const MaterialDefinition> p_material,
                                   WeightedMaterialParameters p_parameters)
            : m_material_def(std::move(p_material)), m_parameters(std::move(p_parameters))
        {
            TORCH_CHECK(this->m_material_def, "WeightedMaterial requires a base law.");
        }

        /// @return Working material owning the base law and independent weight parameters.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of WeightedMaterialDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores WeightedMaterialDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Applies the multiplier after computing the original material response.
    class WeightedMaterialRuntime final : public MaterialsBaseRuntime
    {
    public:
        using Model = WeightedMaterial; ///< Owner of this calculation.

        /// @return Wrapped constitutive runtime on the same device.
        const MaterialsBaseRuntime &get_material() const { return *this->m_material_runtime; }

        /// @return Independent constitutive multipliers [material row,q].
        torch::Tensor get_material_ratio() const;

        /// @param[in] p_F Deformation gradients [material row,q,3,3].
        /// @return Weighted strain energy density [material row,q].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const override;

        /// @param[in] p_F Deformation gradients [material row,q,3,3].
        /// @param[in] p_tangent Whether to compute the constitutive tangent.
        /// @return Weighted first Piola stress and optional tangent.
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                         bool p_tangent) const override;

    private:
        std::shared_ptr<const MaterialsBaseRuntime> m_material_runtime; ///< Base law on the same device.
        torch::Tensor m_rows;           ///< Restricted element rows, undefined for a full block.
        torch::Tensor m_material_ratio; ///< Supplied constitutive multiplier in material row order.

        friend class WeightedMaterial;
    };

    /// Editable WeightedMaterial inputs and per-device calculation snapshots.
    class WeightedMaterial final : public MaterialsBase
    {
    public:
        using Model = WeightedMaterial;                ///< Concrete model.
        using Definition = WeightedMaterialDefinition; ///< Persistent configuration.
        using Parameters = WeightedMaterialParameters; ///< Working inputs.
        using Runtime = WeightedMaterialRuntime;       ///< Device snapshot.

        /// @return Immutable configuration retained for the model lifetime.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// @return Copy of working inputs preserving autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// @param[in] p_parameters New inputs for the next runtime build.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// @return Editable unweighted constitutive law.
        MaterialsBase &get_material() { return *this->m_material; }

        /// @return Read-only unweighted constitutive law.
        const MaterialsBase &get_material() const { return *this->m_material; }

        /// @param[in] p_density Physical density before weighting, in full block row order.
        /// @param[in] p_device Prepared solid device.
        /// @return Mean physical density weighted by the current reference volume of this region.
        torch::Tensor get_volume_fraction(const torch::Tensor &p_density, torch::Device p_device = torch::kCPU) const;

        /// @param[in] p_device Previously built device.
        /// @return Existing device snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// @param[in] p_device Previously built device.
        /// @return Existing read-only device snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// @param[in] p_device Previously built device.
        /// @return Snapshot retained across subsequent builds.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases snapshots before rebuilding the assembly.
        void clear_runtimes() override;

    private:
        std::shared_ptr<const Definition> m_definiition;                        ///< Immutable model inputs.
        Parameters m_parameters;                                                ///< Working parameters.
        std::unordered_map<torch::Device, std::shared_ptr<Runtime>> m_runtimes; ///< Snapshots by device.
        std::shared_ptr<MaterialsBase> m_material; ///< Constitutive model owned by this material.

        /// @param[in] p_definition Retained configuration and initial inputs.
        explicit WeightedMaterial(std::shared_ptr<const Definition> p_definition);

        /// @param[in] p_device Calculation device selected by the owning solid.
        /// @return Weighted constitutive response for the selected rows.
        std::shared_ptr<const MaterialsBaseRuntime> create_runtime(torch::Device p_device) override;

        friend struct WeightedMaterialDefinition;
    };
} // namespace torchfea::topology
