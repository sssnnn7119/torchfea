#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

namespace torchfea
{
    class LinearElastic;

    /// Independently differentiable elastic constants.
    struct LinearElasticParameters final : MaterialParameters
    {
        using Model = LinearElastic; ///< Model accepting these inputs.

        torch::Tensor m_E;  ///< Young's modulus, scalar or [element,quadrature]-broadcastable.
        torch::Tensor m_nu; ///< Poisson's ratio, scalar or [element,quadrature]-broadcastable.

        /// Copies independently differentiable elastic constants into isolated CPU storage.
        ///
        /// @param[in] p_E Young's modulus, scalar or broadcastable to [element,quadrature].
        /// @param[in] p_nu Poisson's ratio with the same broadcast convention.
        LinearElasticParameters(const torch::Tensor &p_E, const torch::Tensor &p_nu)
            : m_E(_clone_tensor(p_E)), m_nu(_clone_tensor(p_nu))
        {
        }

        /// Copies the elastic constants into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        LinearElasticParameters(const LinearElasticParameters &p_source)
            : LinearElasticParameters(p_source.m_E, p_source.m_nu)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        LinearElasticParameters(LinearElasticParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        LinearElasticParameters &operator=(LinearElasticParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        LinearElasticParameters &operator=(const LinearElasticParameters &p_source)
        {
            return *this = p_source.clone();
        }

        /// Copies the constitutive constants to CPU without retaining the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        LinearElasticParameters detached() const
        {
            return LinearElasticParameters(_detach_tensor(this->m_E), _detach_tensor(this->m_nu));
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent elastic constants retaining their autograd graphs.
        LinearElasticParameters clone() const
        {
            return LinearElasticParameters(this->m_E, this->m_nu);
        }
    };

    /// Constitutive law and its initial tensor parameters.
    struct LinearElasticDefinition final : MaterialDefinition, std::enable_shared_from_this<LinearElasticDefinition>
    {
        using Model = LinearElastic; ///< Model created by this definition.

        LinearElasticParameters m_parameters; ///< Initial material constants.

        /// Sets the initial Young's modulus and Poisson ratio for a linear elastic material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit LinearElasticDefinition(LinearElasticParameters p_parameters)
            : m_parameters(std::move(p_parameters))
        {
        }

        /// Creates the linear elastic material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the persistent fields of LinearElasticDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores LinearElasticDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const MaterialDefinition> deserialize(archive::Reader &p_in);
    };

    /// Saint Venant-Kirchhoff constitutive calculations and their prepared elastic constants.
    class LinearElasticRuntime final : public MaterialsBaseRuntime
    {
    public:
        using Model = LinearElastic; ///< Model preparing this snapshot.

        torch::Tensor m_E;  ///< Floating runtime Young's modulus, scalar or [e,q]-broadcastable, with graph.
        torch::Tensor m_nu; ///< Floating runtime Poisson's ratio, scalar or [e,q]-broadcastable, with graph.

        /// Evaluates stored energy density at solid integration points.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3].
        /// @return Stored energy densities [element,quadrature].
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const override;

        /// Evaluates first Piola stress and the optional consistent constitutive tangent.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3].
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return First Piola stress [e,q,i,J] and optional derivative [e,q,i,J,k,L].
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                         bool p_tangent) const override;

    private:
        /// Copies material inputs into independent constitutive calculation storage.
        ///
        /// @param[in] p_parameters Elastic input tensors copied with their autograd graphs.
        /// @param[in] p_device Device selected by the assembly.
        LinearElasticRuntime(const LinearElasticParameters &p_parameters, torch::Device p_device);

        friend class LinearElastic;
    };

    /// Saint Venant–Kirchhoff solid with Green–Lagrange strain.
    class LinearElastic final : public MaterialsBase
    {
    public:
        using Model = LinearElastic;                ///< Concrete model.
        using Definition = LinearElasticDefinition; ///< Persistent inputs.
        using Parameters = LinearElasticParameters; ///< Working inputs.
        using Runtime = LinearElasticRuntime;       ///< Prepared snapshot.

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
        std::shared_ptr<const LinearElasticDefinition> m_definiition;                        ///< Retained topology.
        LinearElasticParameters m_parameters;                                                ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<LinearElasticRuntime>> m_runtimes; ///< Snapshots by device.

        /// Retains the definition and initializes the elastic constants from detached parameter copies.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit LinearElastic(std::shared_ptr<const LinearElasticDefinition> p_definition)
            : m_definiition(std::move(p_definition)),
              m_parameters(this->m_definiition->m_parameters.detached()) {}

        /// Prepares the elastic constants on the requested device for constitutive evaluation.
        ///
        /// @param[in] p_device Calculation device for the material inputs.
        /// @return Prepared constitutive runtime shared with the owning element.
        std::shared_ptr<const MaterialsBaseRuntime> create_runtime(torch::Device p_device) override
        {
            const auto runtime = std::shared_ptr<Runtime>(new Runtime(this->m_parameters, p_device));
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
            return runtime;
        }

        friend struct LinearElasticDefinition;
    };
} // namespace torchfea
