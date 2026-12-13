#pragma once

#include "part/elements/materials/invariant_hyperelastic.h"

#include <memory>
#include <unordered_map>
#include <utility>

namespace torchfea
{
    class Gent;

    /// Differentiable Gent constants.
    struct GentParameters final : MaterialParameters
    {
        using Model = Gent; ///< Model accepting these inputs.

        torch::Tensor m_mu;    ///< Shear modulus.
        torch::Tensor m_Jm;    ///< Limiting first invariant increment.
        torch::Tensor m_kappa; ///< Bulk modulus.

        /// Copies the material fields to CPU, retaining their graphs.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_Jm Limiting first invariant increment.
        /// @param[in] p_kappa Bulk modulus.
        GentParameters(const torch::Tensor &p_mu, const torch::Tensor &p_Jm, const torch::Tensor &p_kappa)
            : m_mu(_clone_tensor(p_mu)), m_Jm(_clone_tensor(p_Jm)), m_kappa(_clone_tensor(p_kappa))
        {
        }

        /// Copies the hyperelastic constants into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        GentParameters(const GentParameters &p_source)
            : GentParameters(p_source.m_mu, p_source.m_Jm, p_source.m_kappa)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        GentParameters(GentParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        GentParameters &operator=(GentParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        GentParameters &operator=(const GentParameters &p_source) { return *this = p_source.clone(); }

        /// Copies the constitutive constants to CPU without retaining the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        GentParameters detached() const
        {
            return GentParameters(_detach_tensor(this->m_mu), _detach_tensor(this->m_Jm),
                                  _detach_tensor(this->m_kappa));
        }

        /// Copies all parameter fields into independent graph-connected storage.
        ///
        /// @return Independent constitutive inputs.
        GentParameters clone() const { return GentParameters(this->m_mu, this->m_Jm, this->m_kappa); }
    };

    /// Constitutive law and its initial tensor parameters.
    struct GentDefinition final : MaterialDefinition, std::enable_shared_from_this<GentDefinition>
    {
        using Model = Gent; ///< Model created by this definition.

        GentParameters m_parameters; ///< Initial material constants.

        /// Sets the initial constants for a compressible Gent material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit GentDefinition(GentParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the Gent material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of GentDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores GentDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared Gent energy, first Piola stress and consistent tangent calculations.
    class GentRuntime final : public InvariantHyperelasticRuntime
    {
    public:
        using Model = Gent; ///< Model preparing this snapshot.

        torch::Tensor m_mu; ///< Shear modulus.
        torch::Tensor m_Jm; ///< Limiting first invariant increment.

    private:
        /// Copies the material inputs to the calculation device.
        ///
        /// @param[in] p_parameters Floating material inputs.
        /// @param[in] p_device Device selected by the assembly.
        GentRuntime(const GentParameters &p_parameters, torch::Device p_device);

        /// @param[in] p_I1 Modified first invariant.
        /// @param[in] p_I2 Modified second invariant when used.
        /// @return Isochoric energy and invariant derivatives.
        Derivatives _derivatives(const torch::Tensor &p_I1, const torch::Tensor &p_I2) const override;

        friend class Gent;
    };

    /// Model inputs for the Gent constitutive law.
    class Gent final : public MaterialsBase
    {
    public:
        using Model = Gent;                ///< Concrete model.
        using Definition = GentDefinition; ///< Persistent inputs.
        using Parameters = GentParameters; ///< Working inputs.
        using Runtime = GentRuntime;       ///< Prepared snapshot.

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
        std::shared_ptr<const GentDefinition> m_definiition; ///< Retained topology.
        GentParameters m_parameters;                         ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<GentRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the definition and initializes the hyperelastic constants from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Gent(std::shared_ptr<const GentDefinition> p_definition)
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

        friend struct GentDefinition;
    };
}  // namespace torchfea
