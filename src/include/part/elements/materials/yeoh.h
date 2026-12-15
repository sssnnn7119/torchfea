#pragma once

#include "part/elements/materials/invariant_hyperelastic.h"

#include <memory>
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
            return YeohParameters(_detach_tensor(this->m_c1), _detach_tensor(this->m_c2), _detach_tensor(this->m_c3),
                                  _detach_tensor(this->m_kappa));
        }

        /// Copies all parameter fields into independent graph-connected storage.
        ///
        /// @return Independent constitutive inputs.
        YeohParameters clone() const { return YeohParameters(this->m_c1, this->m_c2, this->m_c3, this->m_kappa); }
    };

    /// Constitutive law and its initial tensor parameters.
    struct YeohDefinition final : MaterialDefinition, std::enable_shared_from_this<YeohDefinition>
    {
        using Model = Yeoh; ///< Model created by this definition.

        static constexpr std::string_view m_type = "Yeoh"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        YeohParameters m_parameters; ///< Initial material constants.

        /// Sets the initial constants for a compressible Yeoh material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit YeohDefinition(YeohParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the Yeoh material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the fields of YeohDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores YeohDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const MaterialDefinition> read_fields(archive::Reader &p_in);
    };

    /// Model inputs for the Yeoh constitutive law.
    class Yeoh final : public InvariantHyperelastic
    {
    public:
        using Model = Yeoh;                ///< Concrete model.
        using Definition = YeohDefinition; ///< Persistent inputs.
        using Parameters = YeohParameters; ///< Working inputs.

        /// @return Independent copy of the prepared linear coefficient on the current device.
        torch::Tensor get_c1() const { return this->m_c1.clone(); }

        /// @return Independent copy of the prepared quadratic coefficient on the current device.
        torch::Tensor get_c2() const { return this->m_c2.clone(); }

        /// @return Independent copy of the prepared cubic coefficient on the current device.
        torch::Tensor get_c3() const { return this->m_c3.clone(); }

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<MaterialsBase> shallow_copy(torch::Device p_device) const override;

        /// Prepares calculation fields from the current CPU parameters.
        void prepare() override;
        /// @param[in] p_I1 Modified first invariant.
        /// @param[in] p_I2 Modified second invariant when used.
        /// @return Isochoric energy and invariant derivatives.
        InvariantHyperelastic::Derivatives _derivatives(const torch::Tensor &p_I1,
                                                        const torch::Tensor &p_I2) const override;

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
        torch::Tensor m_c1;                                 ///< Linear coefficient.
        torch::Tensor m_c2;                                 ///< Quadratic coefficient.
        torch::Tensor m_c3;                                 ///< Cubic coefficient.
        std::shared_ptr<const YeohDefinition> m_definition; ///< Retained topology.
        std::shared_ptr<const YeohParameters> m_parameters; ///< Independent working inputs.

        /// Creates an empty destination for shallow_copy().
        Yeoh() = default;

        /// Retains the definition and initializes the hyperelastic constants for the active gradient mode.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit Yeoh(std::shared_ptr<const YeohDefinition> p_definition)
            : m_definition(std::move(p_definition)), m_parameters(_initial_parameters(this->m_definition->m_parameters))
        {
        }

        friend struct YeohDefinition;
    };
} // namespace torchfea
