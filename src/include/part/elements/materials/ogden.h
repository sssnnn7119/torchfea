#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <unordered_map>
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

        OgdenParameters m_parameters; ///< Initial material constants.

        /// Sets the initial constants for a compressible Ogden material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit OgdenDefinition(OgdenParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the Ogden material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of OgdenDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores OgdenDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared Ogden energy, first Piola stress and consistent tangent calculations.
    class OgdenRuntime final : public MaterialsBaseRuntime
    {
    public:
        using Model = Ogden; ///< Model preparing this snapshot.

        torch::Tensor m_mu;    ///< Shear modulus.
        torch::Tensor m_alpha; ///< Ogden exponents.
        torch::Tensor m_kappa; ///< Bulk modulus.

        /// Evaluates the original isochoric and volumetric energy density.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3] with positive determinants.
        /// @return Energy densities [element,quadrature] retaining deformation and parameter graphs.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const override;

        /// Evaluates the original analytical constitutive law in the runtime's index convention.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3] with positive determinants.
        /// @param[in] p_tangent Whether to compute the consistent tangent.
        /// @return First Piola stress [e,q,i,J] and optional derivative [e,q,i,J,k,L].
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                         bool p_tangent) const override;

    private:
        /// Copies the material inputs to the calculation device.
        ///
        /// @param[in] p_parameters Floating material inputs.
        /// @param[in] p_device Device selected by the assembly.
        OgdenRuntime(const OgdenParameters &p_parameters, torch::Device p_device);

        friend class Ogden;
    };

    /// Model inputs for the Ogden constitutive law.
    class Ogden final : public MaterialsBase
    {
    public:
        using Model = Ogden;                ///< Concrete model.
        using Definition = OgdenDefinition; ///< Persistent inputs.
        using Parameters = OgdenParameters; ///< Working inputs.
        using Runtime = OgdenRuntime;       ///< Prepared snapshot.

        /// Reads the initial material constants before any working parameter updates.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Copies the current working inputs so changes to the returned tensors do not alter the model.
        ///
        /// @return Independent working inputs retaining autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Copies the supplied parameters for the next runtime build. Existing runtimes keep their values.
        ///
        /// @param[in] p_parameters Working inputs copied with their autograd history.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Looks up the material constants already prepared on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Mutable runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Looks up the material constants already prepared on the requested device.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Read-only runtime borrowed until the device slot is cleared or replaced.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Retains the prepared material constants across later runtime rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases the prepared snapshots of this model.
        void clear_runtimes() override { this->m_runtimes.clear(); }

    private:
        std::shared_ptr<const OgdenDefinition> m_definiition; ///< Retained topology.
        OgdenParameters m_parameters;                         ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<OgdenRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the definition and initializes the hyperelastic constants from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Ogden(std::shared_ptr<const OgdenDefinition> p_definition)
            : m_definiition(std::move(p_definition)), m_parameters(this->m_definiition->m_parameters.detached())
        {
        }

        /// Prepares the hyperelastic constants on the requested device for constitutive evaluation.
        ///
        /// @param[in] p_device Calculation device for the material inputs.
        /// @return Prepared constitutive runtime shared with the owning element.
        std::shared_ptr<const MaterialsBaseRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(new Runtime(this->m_parameters, p_device));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct OgdenDefinition;
    };
}  // namespace torchfea
