#pragma once
#include "model/constraints/base.h"
namespace torchfea
{
    /// Rigid attachment of instance nodes to one reference point.
    struct CoupleDefinition final : ConstraintDefinition
    {
        /// @param[in] p_instance Registered instance name.
        /// @param[in] p_set Node set on the referenced part.
        /// @param[in] p_rp Driving reference point.
        CoupleDefinition(std::string p_instance, std::string p_set, std::string p_rp)
            : m_instance(std::move(p_instance)), m_set(std::move(p_set)), m_rp(std::move(p_rp))
        {
        }
        std::string m_instance;  ///< Dependent instance.
        std::string m_set;       ///< Dependent node set.
        std::string m_rp;        ///< Driving reference point.
        std::unique_ptr<BaseConstraint> build() const override;
    };
    /// Finite rotation rigid coupling with consistent geometric tangent.
    class Couple final : public TypedComponent<CoupleDefinition, EmptyParameters, BaseConstraint>
    {
    public:
        using TypedComponent::TypedComponent;
        void update(const Assembler &p_assembler) override;
        void set_required_DoFs(torch::Tensor &p_mask) const override;
        torch::Tensor get_input_dofs() const override;
        torch::Tensor get_output_dofs() const override;
        torch::Tensor modify_RGC(const torch::Tensor &p_rgc) const override;
        void modify_R_K(const torch::Tensor &p_rgc,
                        torch::Tensor &p_force,
                        torch::Tensor &p_indices,
                        torch::Tensor &p_values) const override;

    private:
        struct Runtime
        {
            torch::Tensor m_offsets;  ///< Reference offsets from the master [node,3].
            torch::Tensor m_nodes;    ///< Full dependent coordinate indices [node,3].
            torch::Tensor m_rp;       ///< Master indices [6].
        };
        Runtime m_runtime;  ///< Resolved kinematics.
    };
}  // namespace torchfea
