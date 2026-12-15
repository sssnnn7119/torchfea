#pragma once

#include "part/elements/dimension3/element_energy.h"

namespace torchfea::topology
{
    class FSkewPenalty;

    /// Continuous inputs for FSkewPenalty.
    struct FSkewPenaltyParameters final : ElementEnergyParameters
    {
        using Model = FSkewPenalty; ///< Model accepting these inputs.

        torch::Tensor m_penalty_factor; ///< Nonnegative coefficient in full block row order.

        /// @param[in] p_penalty_factor Nonnegative coefficient in full block row order.
        explicit FSkewPenaltyParameters(const torch::Tensor &p_penalty_factor)
            : m_penalty_factor(_clone_tensor(p_penalty_factor))
        {
        }

        /// @param[in] p_source Working parameters copied with their computation graph.
        FSkewPenaltyParameters(const FSkewPenaltyParameters &p_source)
            : FSkewPenaltyParameters(p_source.m_penalty_factor)
        {
        }

        /// Transfers ownership of all tensor handles.
        FSkewPenaltyParameters(FSkewPenaltyParameters &&) noexcept = default;

        /// @return Updated parameters owning the transferred tensors.
        FSkewPenaltyParameters &operator=(FSkewPenaltyParameters &&) noexcept = default;

        /// @param[in] p_source Working parameters copied with their computation graph.
        /// @return Updated independent parameter record.
        FSkewPenaltyParameters &operator=(const FSkewPenaltyParameters &p_source) { return *this = p_source.clone(); }

        /// @return Independent initial inputs disconnected from the source graph.
        FSkewPenaltyParameters detached() const
        {
            return FSkewPenaltyParameters(_detach_tensor(this->m_penalty_factor));
        }

        /// @return Independent working inputs retaining autograd history.
        FSkewPenaltyParameters clone() const { return *this; }
    };

    /// Persistent configuration of FSkewPenalty.
    struct FSkewPenaltyDefinition final : ElementEnergyDefinition, std::enable_shared_from_this<FSkewPenaltyDefinition>
    {
        using Model = FSkewPenalty; ///< Working model selected by this definition.

        static constexpr std::string_view m_type = "FSkewPenalty"; ///< Stable archive type name.

        /// @return Type name shared by the archive and C API.
        std::string_view get_type() const noexcept override { return m_type; }

        FSkewPenaltyParameters m_parameters; ///< Initial working inputs.

        /// @param[in] p_parameters Initial pointwise stabilization coefficients.
        explicit FSkewPenaltyDefinition(FSkewPenaltyParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// @return Working model initialized from a detached copy of the inputs.
        std::shared_ptr<ElementEnergy> create_component() const override;

        /// Writes the fields of FSkewPenaltyDefinition.
        /// @param[in,out] p_out Destination archive member.
        void write_fields(archive::Writer &p_out) const override;

        /// Restores FSkewPenaltyDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned after the type tag.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const ElementEnergyDefinition> read_fields(archive::Reader &p_in);
    };

    /// Stabilization energy computed from physical shape Hessians.
    class FSkewPenalty final : public ElementEnergy
    {
    public:
        using Model = FSkewPenalty;                ///< Concrete model.
        using Definition = FSkewPenaltyDefinition; ///< Persistent configuration.
        using Parameters = FSkewPenaltyParameters; ///< Working inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<ElementEnergy> shallow_copy(torch::Device p_device) const override
        {
            auto copy = std::shared_ptr<FSkewPenalty>(new FSkewPenalty());
            copy->m_device = p_device;
            copy->m_definition = this->m_definition;
            copy->m_parameters = this->m_parameters;
            if (this->m_hessians.defined())
            {
                copy->m_penalty_factor = this->m_penalty_factor.to(p_device);
                copy->m_weighted_factor = this->m_weighted_factor.to(p_device);
                copy->m_hessians = this->m_hessians.to(p_device);
            }

            return copy;
        }

        /// @return Immutable configuration retained for the model lifetime.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// @return The constitutive inputs used by this calculation.
        std::shared_ptr<const ElementEnergyDefinition> get_input_definition() const override
        {
            return std::make_shared<Definition>(this->get_parameters());
        }

        /// @return Copy of working inputs preserving autograd history.
        Parameters get_parameters() const { return this->m_parameters->clone(); }

        /// @param[in] p_parameters New inputs for the next preparation.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// @return Nonnegative coefficients [element,q] before multiplication by quadrature weights.
        torch::Tensor get_penalty_factor() const
        {
            return this->m_penalty_factor.expand_as(this->m_weighted_factor).clone();
        }

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @return Integrated skew-gradient penalty.
        torch::Tensor get_potential_energy(const torch::Tensor &p_u) const override;

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @param[in] p_tangent Whether to evaluate the tangent.
        /// @return Local force [e,a,i] and optional tangent [e,a,b,i,j].
        std::pair<torch::Tensor, torch::Tensor> get_force_and_tangent(const torch::Tensor &p_u,
                                                                      bool p_tangent = true) const override;

        /// Resolves geometry after the solid has initialized its quadrature data.
        void prepare() override;

    private:
        torch::Tensor m_penalty_factor;  ///< Prepared coefficient in its original scalar, [e,1] or [e,q] shape.
        torch::Tensor m_weighted_factor; ///< Product of reference weights and penalty coefficients.
        torch::Tensor m_hessians;        ///< Physical shape Hessians [e,q,a,i,j].
        std::shared_ptr<const Definition> m_definition; ///< Immutable model inputs.
        std::shared_ptr<const Parameters> m_parameters; ///< Working parameters.

        /// Creates an empty destination for shallow_copy().
        FSkewPenalty() = default;

        /// @param[in] p_definition Retained configuration and initial inputs.
        explicit FSkewPenalty(std::shared_ptr<const Definition> p_definition);

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @return Skew difference of the displacement Hessian [e,q,I,i,j].
        torch::Tensor _skew(const torch::Tensor &p_u) const;

        friend struct FSkewPenaltyDefinition;
    };
} // namespace torchfea::topology
