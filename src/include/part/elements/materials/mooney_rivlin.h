#pragma once

#include "part/elements/materials/invariant_hyperelastic.h"

#include <memory>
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
        MooneyRivlinParameters(const torch::Tensor &p_c10, const torch::Tensor &p_c01, const torch::Tensor &p_kappa)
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
        MooneyRivlinParameters &operator=(const MooneyRivlinParameters &p_source) { return *this = p_source.clone(); }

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
        MooneyRivlinParameters clone() const { return MooneyRivlinParameters(this->m_c10, this->m_c01, this->m_kappa); }
    };

    /// Constitutive law and its initial tensor parameters.
    struct MooneyRivlinDefinition final : MaterialDefinition, std::enable_shared_from_this<MooneyRivlinDefinition>
    {
        using Model = MooneyRivlin; ///< Model created by this definition.

        static constexpr std::string_view m_type = "MooneyRivlin"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        MooneyRivlinParameters m_parameters; ///< Initial material constants.

        /// Sets the initial constants for a compressible MooneyRivlin material.
        ///
        /// @param[in] p_parameters Initial constitutive inputs.
        explicit MooneyRivlinDefinition(MooneyRivlinParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// Creates the MooneyRivlin material and initializes its working constants.
        ///
        /// @return Model retaining this definition or a copy of a standalone definition.
        std::shared_ptr<MaterialsBase> create_component() const override;

        /// Writes the fields of MooneyRivlinDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores MooneyRivlinDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const MaterialDefinition> read_fields(archive::Reader &p_in);
    };

    /// Model inputs for the MooneyRivlin constitutive law.
    class MooneyRivlin final : public InvariantHyperelastic
    {
    public:
        using Model = MooneyRivlin;                ///< Concrete model.
        using Definition = MooneyRivlinDefinition; ///< Persistent inputs.
        using Parameters = MooneyRivlinParameters; ///< Working inputs.

        /// @return Independent copy of the prepared first invariant coefficient on the current device.
        torch::Tensor get_c10() const { return this->m_c10.clone(); }

        /// @return Independent copy of the prepared second invariant coefficient on the current device.
        torch::Tensor get_c01() const { return this->m_c01.clone(); }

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
        torch::Tensor m_c10;                                        ///< First invariant coefficient.
        torch::Tensor m_c01;                                        ///< Second invariant coefficient.
        std::shared_ptr<const MooneyRivlinDefinition> m_definition; ///< Retained topology.
        std::shared_ptr<const MooneyRivlinParameters> m_parameters; ///< Independent working inputs.

        /// Creates an empty destination for shallow_copy().
        MooneyRivlin() = default;

        /// Retains the definition and initializes the hyperelastic constants for the active gradient mode.
        ///
        /// @param[in] p_definition Immutable inputs retained by the factory.
        explicit MooneyRivlin(std::shared_ptr<const MooneyRivlinDefinition> p_definition)
            : m_definition(std::move(p_definition)), m_parameters(_initial_parameters(this->m_definition->m_parameters))
        {
        }

        friend struct MooneyRivlinDefinition;
    };
} // namespace torchfea
