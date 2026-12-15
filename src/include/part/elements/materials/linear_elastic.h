#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <optional>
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
        LinearElasticParameters &operator=(const LinearElasticParameters &p_source) { return *this = p_source.clone(); }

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
        LinearElasticParameters clone() const { return LinearElasticParameters(this->m_E, this->m_nu); }
    };

    /// Constitutive law and its initial tensor parameters.
    struct LinearElasticDefinition final : MaterialDefinition, std::enable_shared_from_this<LinearElasticDefinition>
    {
        using Model = LinearElastic; ///< Model created by this definition.

        static constexpr std::string_view m_type = "LinearElastic"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        LinearElasticParameters m_parameters; ///< Initial material constants.

        /// Sets the initial Young's modulus and Poisson ratio for a linear elastic material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit LinearElasticDefinition(LinearElasticParameters p_parameters) : m_parameters(std::move(p_parameters))
        {
        }

        /// Creates the linear elastic material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the fields of LinearElasticDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores LinearElasticDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const MaterialDefinition> read_fields(archive::Reader &p_in);
    };

    /// Saint Venant–Kirchhoff solid with Green–Lagrange strain.
    class LinearElastic final : public MaterialsBase
    {
    public:
        using Model = LinearElastic;                ///< Concrete model.
        using Definition = LinearElasticDefinition; ///< Persistent inputs.
        using Parameters = LinearElasticParameters; ///< Working inputs.

        /// @return Independent copy of the prepared Young's modulus on the current device.
        torch::Tensor get_E() const { return this->m_E.clone(); }

        /// @return Independent copy of the prepared Poisson's ratio on the current device.
        torch::Tensor get_nu() const { return this->m_nu.clone(); }

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<MaterialsBase> shallow_copy(torch::Device p_device) const override;

        /// Prepares calculation fields from the current CPU parameters.
        void prepare() override;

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
        torch::Tensor m_E;  ///< Prepared Young's modulus, scalar or [e,q]-broadcastable, with graph.
        torch::Tensor m_nu; ///< Prepared Poisson's ratio, scalar or [e,q]-broadcastable, with graph.
        std::shared_ptr<const LinearElasticDefinition> m_definition; ///< Retained topology.
        std::shared_ptr<const LinearElasticParameters> m_parameters; ///< Independent working inputs.

        /// @param[in] p_F Deformation gradients [element,quadrature,3,3].
        /// @return First Lame constant and shear modulus with the deformation tensor options.
        std::pair<torch::Tensor, torch::Tensor> _lame(const torch::Tensor &p_F) const;

        /// Creates an empty destination for shallow_copy().
        LinearElastic() = default;

        /// Retains the definition and initializes the elastic constants for the active gradient mode.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit LinearElastic(std::shared_ptr<const LinearElasticDefinition> p_definition)
            : m_definition(std::move(p_definition)), m_parameters(_initial_parameters(this->m_definition->m_parameters))
        {
        }

        friend struct LinearElasticDefinition;
    };
} // namespace torchfea
