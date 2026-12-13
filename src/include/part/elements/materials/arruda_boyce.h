#pragma once

#include "part/elements/materials/invariant_hyperelastic.h"

#include <memory>
#include <unordered_map>
#include <utility>

namespace torchfea
{
    class ArrudaBoyce;

    /// Differentiable ArrudaBoyce constants.
    struct ArrudaBoyceParameters final : MaterialParameters
    {
        using Model = ArrudaBoyce; ///< Model accepting these inputs.

        torch::Tensor m_mu;    ///< Shear modulus.
        torch::Tensor m_N;     ///< Number of chain segments.
        torch::Tensor m_kappa; ///< Bulk modulus.

        /// Copies the material fields to CPU, retaining their graphs.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_N Number of chain segments.
        /// @param[in] p_kappa Bulk modulus.
        ArrudaBoyceParameters(const torch::Tensor &p_mu, const torch::Tensor &p_N, const torch::Tensor &p_kappa)
            : m_mu(_clone_tensor(p_mu)), m_N(_clone_tensor(p_N)), m_kappa(_clone_tensor(p_kappa))
        {
        }

        /// Copies the hyperelastic constants into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        ArrudaBoyceParameters(const ArrudaBoyceParameters &p_source)
            : ArrudaBoyceParameters(p_source.m_mu, p_source.m_N, p_source.m_kappa)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        ArrudaBoyceParameters(ArrudaBoyceParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        ArrudaBoyceParameters &operator=(ArrudaBoyceParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        ArrudaBoyceParameters &operator=(const ArrudaBoyceParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Copies the constitutive constants to CPU without retaining the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        ArrudaBoyceParameters detached() const
        {
            return ArrudaBoyceParameters(_detach_tensor(this->m_mu), _detach_tensor(this->m_N),
                                         _detach_tensor(this->m_kappa));
        }

        /// Copies all parameter fields into independent graph-connected storage.
        ///
        /// @return Independent constitutive inputs.
        ArrudaBoyceParameters clone() const
        {
            return ArrudaBoyceParameters(this->m_mu, this->m_N, this->m_kappa);
        }
    };

    /// Constitutive law and its initial tensor parameters.
    struct ArrudaBoyceDefinition final : MaterialDefinition, std::enable_shared_from_this<ArrudaBoyceDefinition>
    {
        using Model = ArrudaBoyce; ///< Model created by this definition.

        ArrudaBoyceParameters m_parameters; ///< Initial material constants.

        bool m_abaqus_volume; ///< Use the Abaqus eight-chain volume energy instead of the default quadratic law.

        /// Sets the initial constants for a compressible ArrudaBoyce material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        /// @param[in] p_abaqus_volume Preserve native Abaqus Arruda-Boyce volumetric behavior.
        explicit ArrudaBoyceDefinition(ArrudaBoyceParameters p_parameters, bool p_abaqus_volume = false)
            : m_parameters(std::move(p_parameters)), m_abaqus_volume(p_abaqus_volume)
        {
        }

        /// Creates the ArrudaBoyce material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of ArrudaBoyceDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores ArrudaBoyceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared ArrudaBoyce energy, first Piola stress and consistent tangent calculations.
    class ArrudaBoyceRuntime final : public InvariantHyperelasticRuntime
    {
    public:
        using Model = ArrudaBoyce; ///< Model preparing this snapshot.

        torch::Tensor m_mu; ///< Shear modulus.
        torch::Tensor m_N;  ///< Number of chain segments.

    private:
        /// Copies the material inputs to the calculation device.
        ///
        /// @param[in] p_parameters Floating material inputs.
        /// @param[in] p_device Device selected by the assembly.
        /// @param[in] p_abaqus_volume Use the Abaqus eight-chain volume energy.
        ArrudaBoyceRuntime(const ArrudaBoyceParameters &p_parameters, torch::Device p_device,
                           bool p_abaqus_volume);

        /// @param[in] p_I1 Modified first invariant.
        /// @param[in] p_I2 Modified second invariant when used.
        /// @return Isochoric energy and invariant derivatives.
        Derivatives _derivatives(const torch::Tensor &p_I1, const torch::Tensor &p_I2) const override;

        friend class ArrudaBoyce;
    };

    /// Model inputs for the ArrudaBoyce constitutive law.
    class ArrudaBoyce final : public MaterialsBase
    {
    public:
        using Model = ArrudaBoyce;                ///< Concrete model.
        using Definition = ArrudaBoyceDefinition; ///< Persistent inputs.
        using Parameters = ArrudaBoyceParameters; ///< Working inputs.
        using Runtime = ArrudaBoyceRuntime;       ///< Prepared snapshot.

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
        std::shared_ptr<const ArrudaBoyceDefinition> m_definiition; ///< Retained topology.
        ArrudaBoyceParameters m_parameters;                         ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<ArrudaBoyceRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// Retains the definition and initializes the hyperelastic constants from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit ArrudaBoyce(std::shared_ptr<const ArrudaBoyceDefinition> p_definition)
            : m_definiition(std::move(p_definition)), m_parameters(this->m_definiition->m_parameters.detached())
        {
        }

        /// Prepares the hyperelastic constants on the requested device for constitutive evaluation.
        ///
        /// @param[in] p_device Calculation device for the material inputs.
        /// @return Prepared constitutive runtime shared with the owning element.
        std::shared_ptr<const MaterialsBaseRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(
                new Runtime(this->m_parameters, p_device, this->m_definiition->m_abaqus_volume));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct ArrudaBoyceDefinition;
    };
}  // namespace torchfea
