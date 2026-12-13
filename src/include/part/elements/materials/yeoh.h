#pragma once

#include "part/elements/materials/invariant_hyperelastic.h"

#include <memory>
#include <unordered_map>
#include <utility>

namespace torchfea
{
    class Yeoh;

    /// Differentiable Yeoh constants.
    struct YeohParameters final : MaterialParameters
    {
        using Model = Yeoh; ///< Model accepting these inputs.

        torch::Tensor m_c1;    ///< Linear coefficient.
        torch::Tensor m_c2;    ///< Quadratic coefficient.
        torch::Tensor m_c3;    ///< Cubic coefficient.
        torch::Tensor m_kappa; ///< Bulk modulus.

        /// Copies the material fields to CPU, retaining their graphs.
        /// @param[in] p_c1 Linear coefficient.
        /// @param[in] p_c2 Quadratic coefficient.
        /// @param[in] p_c3 Cubic coefficient.
        /// @param[in] p_kappa Bulk modulus.
        YeohParameters(const torch::Tensor &p_c1, const torch::Tensor &p_c2, const torch::Tensor &p_c3,
                       const torch::Tensor &p_kappa)
            : m_c1(_clone_tensor(p_c1)), m_c2(_clone_tensor(p_c2)), m_c3(_clone_tensor(p_c3)),
              m_kappa(_clone_tensor(p_kappa))
        {
        }

        /// Copies the hyperelastic constants into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        YeohParameters(const YeohParameters &p_source)
            : YeohParameters(p_source.m_c1, p_source.m_c2, p_source.m_c3, p_source.m_kappa)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        YeohParameters(YeohParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        YeohParameters &operator=(YeohParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        YeohParameters &operator=(const YeohParameters &p_source) { return *this = p_source.clone(); }

        /// Copies the constitutive constants to CPU without retaining the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        YeohParameters detached() const
        {
            return YeohParameters(_detach_tensor(this->m_c1), _detach_tensor(this->m_c2),
                                  _detach_tensor(this->m_c3), _detach_tensor(this->m_kappa));
        }

        /// Copies all parameter fields into independent graph-connected storage.
        ///
        /// @return Independent constitutive inputs.
        YeohParameters clone() const
        {
            return YeohParameters(this->m_c1, this->m_c2, this->m_c3, this->m_kappa);
        }
    };

    /// Constitutive law and its initial tensor parameters.
    struct YeohDefinition final : MaterialDefinition, std::enable_shared_from_this<YeohDefinition>
    {
        using Model = Yeoh; ///< Model created by this definition.

        YeohParameters m_parameters; ///< Initial material constants.

        /// Sets the initial constants for a compressible Yeoh material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit YeohDefinition(YeohParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the Yeoh material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of YeohDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores YeohDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared Yeoh energy, first Piola stress and consistent tangent calculations.
    class YeohRuntime final : public InvariantHyperelasticRuntime
    {
    public:
        using Model = Yeoh; ///< Model preparing this snapshot.

        torch::Tensor m_c1; ///< Linear coefficient.
        torch::Tensor m_c2; ///< Quadratic coefficient.
        torch::Tensor m_c3; ///< Cubic coefficient.

    private:
        /// Copies the material inputs to the calculation device.
        ///
        /// @param[in] p_parameters Floating material inputs.
        /// @param[in] p_device Device selected by the assembly.
        YeohRuntime(const YeohParameters &p_parameters, torch::Device p_device);

        /// @param[in] p_I1 Modified first invariant.
        /// @param[in] p_I2 Modified second invariant when used.
        /// @return Isochoric energy and invariant derivatives.
        Derivatives _derivatives(const torch::Tensor &p_I1, const torch::Tensor &p_I2) const override;

        friend class Yeoh;
    };

    /// Model inputs for the Yeoh constitutive law.
    class Yeoh final : public MaterialsBase
    {
    public:
        using Model = Yeoh;                ///< Concrete model.
        using Definition = YeohDefinition; ///< Persistent inputs.
        using Parameters = YeohParameters; ///< Working inputs.
        using Runtime = YeohRuntime;       ///< Prepared snapshot.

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
        std::shared_ptr<const YeohDefinition> m_definiition; ///< Retained topology.
        YeohParameters m_parameters;                         ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<YeohRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the definition and initializes the hyperelastic constants from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Yeoh(std::shared_ptr<const YeohDefinition> p_definition)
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

        friend struct YeohDefinition;
    };
}  // namespace torchfea
