#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

namespace torchfea
{
    class NeoHookean;

    /// Differentiable shear and bulk moduli in the model's stress units.
    struct NeoHookeanParameters final : MaterialParameters
    {
        using Model = NeoHookean; ///< Model accepting these inputs.

        torch::Tensor m_mu;     ///< Shear modulus, scalar or [element,quadrature]-broadcastable.
        torch::Tensor m_kappa;  ///< Bulk modulus, scalar or [element,quadrature]-broadcastable.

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
        NeoHookeanParameters &operator=(const NeoHookeanParameters &p_source)
        {
            return *this = p_source.clone();
        }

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
        NeoHookeanParameters clone() const
        {
            return NeoHookeanParameters(this->m_mu, this->m_kappa);
        }
    };

    /// Constitutive law and its initial tensor parameters.
    struct NeoHookeanDefinition final : MaterialDefinition, std::enable_shared_from_this<NeoHookeanDefinition>
    {
        using Model = NeoHookean; ///< Model created by this definition.

        NeoHookeanParameters m_parameters; ///< Initial material constants.

        /// Sets the initial shear and bulk moduli for a compressible Neo-Hookean material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit NeoHookeanDefinition(NeoHookeanParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the Neo-Hookean material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of NeoHookeanDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores NeoHookeanDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared Neo-Hookean energy, first Piola stress and consistent tangent calculations.
    class NeoHookeanRuntime final : public MaterialsBaseRuntime
    {
    public:
        using Model = NeoHookean; ///< Model preparing this snapshot.

        torch::Tensor m_mu;     ///< Independent prepared shear modulus retaining its input graph.
        torch::Tensor m_kappa;  ///< Independent prepared bulk modulus retaining its input graph.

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
        /// @param[in] p_parameters Floating shear and bulk modulus inputs.
        /// @param[in] p_device Device selected by the assembly.
        NeoHookeanRuntime(const NeoHookeanParameters &p_parameters, torch::Device p_device);

        friend class NeoHookean;
    };

    /// Model inputs for the original compressible Neo-Hookean constitutive law.
    class NeoHookean final : public MaterialsBase
    {
    public:
        using Model = NeoHookean; ///< Concrete model.
        using Definition = NeoHookeanDefinition; ///< Persistent inputs.
        using Parameters = NeoHookeanParameters; ///< Working inputs.
        using Runtime = NeoHookeanRuntime; ///< Prepared snapshot.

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
        std::shared_ptr<const NeoHookeanDefinition> m_definiition; ///< Retained topology.
        NeoHookeanParameters m_parameters; ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<NeoHookeanRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the definition and initializes the hyperelastic constants from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit NeoHookean(std::shared_ptr<const NeoHookeanDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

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

        friend struct NeoHookeanDefinition;
    };
}  // namespace torchfea
