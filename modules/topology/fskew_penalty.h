#pragma once

#include "part/elements/dimension3/element_energy.h"

#include <unordered_map>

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

        FSkewPenaltyParameters m_parameters; ///< Initial working inputs.

        /// @param[in] p_parameters Initial pointwise stabilization coefficients.
        explicit FSkewPenaltyDefinition(FSkewPenaltyParameters p_parameters) : m_parameters(std::move(p_parameters)) {}

        /// @return Working model initialized from a detached copy of the inputs.
        std::shared_ptr<ElementEnergy> create_component() const override;

        /// Writes the persistent fields of FSkewPenaltyDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores FSkewPenaltyDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static std::shared_ptr<const ElementEnergyDefinition> deserialize(archive::Reader &p_in);
    };

    /// Prepared device data of FSkewPenalty, shared by all instances of the part.
    class FSkewPenaltyRuntime final : public ElementEnergyRuntime
    {
    public:
        using Model = FSkewPenalty; ///< Working model preparing this snapshot.

        /// @return Nonnegative coefficients [element,q] before multiplication by quadrature weights.
        torch::Tensor get_penalty_factor() const { return this->m_penalty_factor.clone(); }

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @return Integrated skew-gradient penalty.
        torch::Tensor get_potential_energy(const torch::Tensor &p_u) const override;

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @param[in] p_tangent Whether to evaluate the tangent.
        /// @return Local force [e,a,i] and optional tangent [e,a,b,i,j].
        std::pair<torch::Tensor, torch::Tensor> get_force_and_tangent(const torch::Tensor &p_u,
                                                                      bool p_tangent = true) const override;

    private:
        torch::Tensor m_penalty_factor;  ///< Input expanded over the integration points during initialization.
        torch::Tensor m_weighted_factor; ///< Product of reference weights and penalty coefficients.
        torch::Tensor m_hessians;        ///< Physical shape Hessians [e,q,a,i,j].

        /// Resolves geometry after the solid has initialized its quadrature data.
        void initialize() override;

        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @return Skew difference of the displacement Hessian [e,q,I,i,j].
        torch::Tensor _skew(const torch::Tensor &p_u) const;

        friend class FSkewPenalty;
    };

    /// Editable FSkewPenalty inputs and per-device calculation snapshots.
    class FSkewPenalty final : public ElementEnergy
    {
    public:
        using Model = FSkewPenalty;                ///< Concrete model.
        using Definition = FSkewPenaltyDefinition; ///< Persistent configuration.
        using Parameters = FSkewPenaltyParameters; ///< Working inputs.
        using Runtime = FSkewPenaltyRuntime;       ///< Device snapshot.

        /// @return Immutable configuration retained for the model lifetime.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// @return Copy of working inputs preserving autograd history.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// @param[in] p_parameters New inputs for the next runtime build.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// @param[in] p_device Previously built device.
        /// @return Existing device snapshot.
        Runtime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// @param[in] p_device Previously built device.
        /// @return Existing read-only device snapshot.
        const Runtime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// @param[in] p_device Previously built device.
        /// @return Snapshot retained across subsequent builds.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Releases snapshots before rebuilding the assembly.
        void clear_runtimes() override;

    private:
        std::shared_ptr<const Definition> m_definiition;                        ///< Immutable model inputs.
        Parameters m_parameters;                                                ///< Working parameters.
        std::unordered_map<torch::Device, std::shared_ptr<Runtime>> m_runtimes; ///< Snapshots by device.

        /// @param[in] p_definition Retained configuration and initial inputs.
        explicit FSkewPenalty(std::shared_ptr<const Definition> p_definition);

        /// @param[in] p_device Calculation device of the owning solid.
        /// @return Lightweight snapshot awaiting geometry initialization.
        std::shared_ptr<ElementEnergyRuntime> create_runtime(torch::Device p_device) override;

        friend struct FSkewPenaltyDefinition;
    };
} // namespace torchfea::topology
