#pragma once

#include "part/elements/materials/invariant_hyperelastic.h"

#include <memory>
#include <unordered_map>
#include <utility>

namespace torchfea
{
    class MooneyRivlin;

    /// Differentiable MooneyRivlin constants.
    struct MooneyRivlinParameters final : MaterialParameters
    {
        using Model = MooneyRivlin; ///< Model accepting these inputs.

        torch::Tensor m_c10;   ///< First invariant coefficient.
        torch::Tensor m_c01;   ///< Second invariant coefficient.
        torch::Tensor m_kappa; ///< Bulk modulus.

        /// Copies the material fields to CPU, retaining their graphs.
        /// @param[in] p_c10 First invariant coefficient.
        /// @param[in] p_c01 Second invariant coefficient.
        /// @param[in] p_kappa Bulk modulus.
        MooneyRivlinParameters(const torch::Tensor &p_c10, const torch::Tensor &p_c01,
                               const torch::Tensor &p_kappa)
            : m_c10(_clone_tensor(p_c10)), m_c01(_clone_tensor(p_c01)), m_kappa(_clone_tensor(p_kappa))
        {
        }

        /// Copies the hyperelastic constants into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        MooneyRivlinParameters(const MooneyRivlinParameters &p_source)
            : MooneyRivlinParameters(p_source.m_c10, p_source.m_c01, p_source.m_kappa)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        MooneyRivlinParameters(MooneyRivlinParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        MooneyRivlinParameters &operator=(MooneyRivlinParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        MooneyRivlinParameters &operator=(const MooneyRivlinParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Copies the constitutive constants to CPU without retaining the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        MooneyRivlinParameters detached() const
        {
            return MooneyRivlinParameters(_detach_tensor(this->m_c10), _detach_tensor(this->m_c01),
                                          _detach_tensor(this->m_kappa));
        }

        /// Copies all parameter fields into independent graph-connected storage.
        ///
        /// @return Independent constitutive inputs.
        MooneyRivlinParameters clone() const
        {
            return MooneyRivlinParameters(this->m_c10, this->m_c01, this->m_kappa);
        }
    };

    /// Constitutive law and its initial tensor parameters.
    struct MooneyRivlinDefinition final : MaterialDefinition,
                                          std::enable_shared_from_this<MooneyRivlinDefinition>
    {
        using Model = MooneyRivlin; ///< Model created by this definition.

        MooneyRivlinParameters m_parameters; ///< Initial material constants.

        /// Sets the initial constants for a compressible MooneyRivlin material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit MooneyRivlinDefinition(MooneyRivlinParameters p_parameters)
            : m_parameters(std::move(p_parameters))
        {
        }

        /// Creates the MooneyRivlin material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of MooneyRivlinDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores MooneyRivlinDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared MooneyRivlin energy, first Piola stress and consistent tangent calculations.
    class MooneyRivlinRuntime final : public InvariantHyperelasticRuntime
    {
    public:
        using Model = MooneyRivlin; ///< Model preparing this snapshot.

        torch::Tensor m_c10; ///< First invariant coefficient.
        torch::Tensor m_c01; ///< Second invariant coefficient.

    private:
        /// Copies the material inputs to the calculation device.
        ///
        /// @param[in] p_parameters Floating material inputs.
        /// @param[in] p_device Device selected by the assembly.
        MooneyRivlinRuntime(const MooneyRivlinParameters &p_parameters, torch::Device p_device);

        /// @param[in] p_I1 Modified first invariant.
        /// @param[in] p_I2 Modified second invariant when used.
        /// @return Isochoric energy and invariant derivatives.
        Derivatives _derivatives(const torch::Tensor &p_I1, const torch::Tensor &p_I2) const override;

        friend class MooneyRivlin;
    };

    /// Model inputs for the MooneyRivlin constitutive law.
    class MooneyRivlin final : public MaterialsBase
    {
    public:
        using Model = MooneyRivlin;                ///< Concrete model.
        using Definition = MooneyRivlinDefinition; ///< Persistent inputs.
        using Parameters = MooneyRivlinParameters; ///< Working inputs.
        using Runtime = MooneyRivlinRuntime;       ///< Prepared snapshot.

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
        std::shared_ptr<const MooneyRivlinDefinition> m_definiition; ///< Retained topology.
        MooneyRivlinParameters m_parameters;                         ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<MooneyRivlinRuntime>>
            m_runtimes; ///< Snapshots by device.

        /// Retains the definition and initializes the hyperelastic constants from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit MooneyRivlin(std::shared_ptr<const MooneyRivlinDefinition> p_definition)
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

        friend struct MooneyRivlinDefinition;
    };
}  // namespace torchfea
