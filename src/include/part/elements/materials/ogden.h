#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <utility>

namespace torchfea
{
    class Ogden;

    /// Differentiable Ogden constants.
    struct OgdenParameters final : MaterialParameters
    {
        using Model = Ogden; ///< Model accepting these inputs.

        torch::Tensor m_mu;    ///< Shear modulus.
        torch::Tensor m_alpha; ///< Ogden exponents.
        torch::Tensor m_kappa; ///< Bulk modulus.

        /// Copies the material fields to CPU, retaining their graphs.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_alpha Ogden exponents.
        /// @param[in] p_kappa Bulk modulus.
        OgdenParameters(const torch::Tensor &p_mu, const torch::Tensor &p_alpha, const torch::Tensor &p_kappa)
            : m_mu(_clone_tensor(p_mu)), m_alpha(_clone_tensor(p_alpha)), m_kappa(_clone_tensor(p_kappa))
        {
        }

        /// Copies the hyperelastic constants into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        OgdenParameters(const OgdenParameters &p_source)
            : OgdenParameters(p_source.m_mu, p_source.m_alpha, p_source.m_kappa)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        OgdenParameters(OgdenParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        OgdenParameters &operator=(OgdenParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        OgdenParameters &operator=(const OgdenParameters &p_source) { return *this = p_source.clone(); }

        /// Copies the constitutive constants to CPU without retaining the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        OgdenParameters detached() const
        {
            return OgdenParameters(_detach_tensor(this->m_mu), _detach_tensor(this->m_alpha),
                                   _detach_tensor(this->m_kappa));
        }

        /// Copies all parameter fields into independent graph-connected storage.
        ///
        /// @return Independent constitutive inputs.
        OgdenParameters clone() const { return OgdenParameters(this->m_mu, this->m_alpha, this->m_kappa); }
    };

    /// Constitutive law and its initial tensor parameters.
    struct OgdenDefinition final : MaterialDefinition, std::enable_shared_from_this<OgdenDefinition>
    {
        using Model = Ogden; ///< Model created by this definition.

        static constexpr std::string_view m_type = "Ogden"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        OgdenParameters m_parameters; ///< Initial material constants.

        /// Sets the initial constants for a compressible Ogden material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit OgdenDefinition(OgdenParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the Ogden material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the fields of OgdenDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores OgdenDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const MaterialDefinition> read_fields(archive::Reader &p_in);
    };

    /// Model inputs for the Ogden constitutive law.
    class Ogden final : public MaterialsBase
    {
    public:
        using Model = Ogden;                ///< Concrete model.
        using Definition = OgdenDefinition; ///< Persistent inputs.
        using Parameters = OgdenParameters; ///< Working inputs.

        /// @return Independent copy of the prepared shear modulus on the current device.
        torch::Tensor get_mu() const { return this->m_mu.clone(); }

        /// @return Independent copy of the prepared Ogden exponents on the current device.
        torch::Tensor get_alpha() const { return this->m_alpha.clone(); }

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
        torch::Tensor m_mu;                                  ///< Shear modulus.
        torch::Tensor m_alpha;                               ///< Ogden exponents.
        torch::Tensor m_kappa;                               ///< Bulk modulus.
        std::shared_ptr<const OgdenDefinition> m_definition; ///< Retained topology.
        std::shared_ptr<const OgdenParameters> m_parameters; ///< Independent working inputs.

        /// Creates an empty destination for shallow_copy().
        Ogden() = default;

        /// Retains the definition and initializes the hyperelastic constants for the active gradient mode.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Ogden(std::shared_ptr<const OgdenDefinition> p_definition)
            : m_definition(std::move(p_definition)), m_parameters(_initial_parameters(this->m_definition->m_parameters))
        {
        }

        friend struct OgdenDefinition;
    };
} // namespace torchfea
