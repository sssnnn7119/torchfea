#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <optional>
#include <utility>

namespace torchfea
{
    class NeoHookean;

    /// Differentiable shear and bulk moduli in the model's stress units.
    struct NeoHookeanParameters final : MaterialParameters
    {
        using Model = NeoHookean; ///< Model accepting these inputs.

        torch::Tensor m_mu;    ///< Shear modulus, scalar or [element,quadrature]-broadcastable.
        torch::Tensor m_kappa; ///< Bulk modulus, scalar or [element,quadrature]-broadcastable.

        /// Copies the moduli into independent CPU parameter storage, retaining their graphs.
        ///
        /// @param[in] p_mu Positive shear modulus, scalar or broadcastable to [element,quadrature].
        /// @param[in] p_kappa Positive bulk modulus with the same broadcasting convention.
        NeoHookeanParameters(const torch::Tensor &p_mu, const torch::Tensor &p_kappa)
            : m_mu(_clone_tensor(p_mu)), m_kappa(_clone_tensor(p_kappa))
        {
        }

        /// Copies the hyperelastic constants into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        NeoHookeanParameters(const NeoHookeanParameters &p_source)
            : NeoHookeanParameters(p_source.m_mu, p_source.m_kappa)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        NeoHookeanParameters(NeoHookeanParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        NeoHookeanParameters &operator=(NeoHookeanParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        NeoHookeanParameters &operator=(const NeoHookeanParameters &p_source) { return *this = p_source.clone(); }

        /// Copies the constitutive constants to CPU without retaining the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        NeoHookeanParameters detached() const
        {
            return NeoHookeanParameters(_detach_tensor(this->m_mu), _detach_tensor(this->m_kappa));
        }

        /// Copies both parameter fields into independent graph-connected storage.
        ///
        /// @return Independent shear and bulk modulus tensors.
        NeoHookeanParameters clone() const { return NeoHookeanParameters(this->m_mu, this->m_kappa); }
    };

    /// Constitutive law and its initial tensor parameters.
    struct NeoHookeanDefinition final : MaterialDefinition, std::enable_shared_from_this<NeoHookeanDefinition>
    {
        using Model = NeoHookean; ///< Model created by this definition.

        static constexpr std::string_view m_type = "NeoHookean"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        NeoHookeanParameters m_parameters; ///< Initial material constants.

        /// Sets the initial shear and bulk moduli for a compressible Neo-Hookean material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit NeoHookeanDefinition(NeoHookeanParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the Neo-Hookean material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the fields of NeoHookeanDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores NeoHookeanDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const MaterialDefinition> read_fields(archive::Reader &p_in);
    };

    /// Model inputs for the original compressible Neo-Hookean constitutive law.
    class NeoHookean final : public MaterialsBase
    {
    public:
        using Model = NeoHookean;                ///< Concrete model.
        using Definition = NeoHookeanDefinition; ///< Persistent inputs.
        using Parameters = NeoHookeanParameters; ///< Working inputs.

        /// @return Independent copy of the prepared shear modulus on the current device.
        torch::Tensor get_mu() const { return this->m_mu.clone(); }

        /// @return Independent copy of the prepared bulk modulus on the current device.
        torch::Tensor get_kappa() const { return this->m_kappa.clone(); }

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<MaterialsBase> shallow_copy(torch::Device p_device) const override;

        /// Prepares calculation fields from the current CPU parameters.
        void prepare() override;

        /// Evaluates the original isochoric and volumetric energy density.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3] with positive determinants.
        /// @return Energy densities [element,quadrature] retaining deformation and parameter graphs.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const override;

        /// Evaluates the original analytical constitutive law in the element index convention.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3] with positive determinants.
        /// @param[in] p_tangent Whether to compute the consistent tangent.
        /// @return First Piola stress [e,q,i,J] and optional derivative [e,q,i,J,k,L].
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                         bool p_tangent) const override;

        /// Reads the initial material constants before any working parameter updates.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// @return The constitutive inputs used by this calculation.
        std::shared_ptr<const MaterialDefinition> get_input_definition() const override
        {
            return std::make_shared<Definition>(this->get_parameters());
        }

        /// Copies the current working inputs so changes to the returned tensors do not alter the model.
        ///
        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters->clone(); }

        /// Copies the supplied parameters for the next preparation.
        ///
        /// @param[in] p_parameters Working inputs copied with their autograd history.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

    private:
        torch::Tensor m_mu;                                       ///< Prepared shear modulus retaining its input graph.
        torch::Tensor m_kappa;                                    ///< Prepared bulk modulus retaining its input graph.
        std::shared_ptr<const NeoHookeanDefinition> m_definition; ///< Retained topology.
        std::shared_ptr<const NeoHookeanParameters> m_parameters; ///< Independent working inputs.

        /// Creates an empty destination for shallow_copy().
        NeoHookean() = default;

        /// Retains the definition and initializes the hyperelastic constants for the active gradient mode.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit NeoHookean(std::shared_ptr<const NeoHookeanDefinition> p_definition)
            : m_definition(std::move(p_definition)), m_parameters(_initial_parameters(this->m_definition->m_parameters))
        {
        }

        friend struct NeoHookeanDefinition;
    };
} // namespace torchfea
