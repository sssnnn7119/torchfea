#pragma once

#include "assembly/constraints/base.h"

#include <memory>
#include <string>
#include <utility>

namespace torchfea
{
    /// Rigid attachment of instance nodes to one reference point.
    struct CoupleDefinition final : ConstraintDefinition
    {
        /// Defines a finite-rotation rigid attachment to a reference point.
        ///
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
        /// Constructs a fresh unbound calculation component from this definition.
        ///
        /// @return New independently owned component with unresolved runtime references.
        std::unique_ptr<BaseConstraint> build() const override;
    };

    /// Resolved kinematics of one rigid-coupling calculation component.
    struct CoupleRuntime
    {
        torch::Tensor m_offsets;  ///< Reference offsets from the master [node,3].
        torch::Tensor m_nodes;    ///< Full dependent coordinate indices [node,3].
        torch::Tensor m_rp;       ///< Master indices [6].
    };

    /// Finite rotation rigid coupling with consistent geometric tangent.
    class Couple final
        : public TypedComponent<CoupleDefinition, EmptyParameters, CoupleRuntime, BaseConstraint>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Provides the full-coordinate indices read by the kinematic relation.
        ///
        /// @return Full-coordinate indices of the driving reference point, int64.
        torch::Tensor get_input_dofs() const override;

        /// Provides the full-coordinate indices prescribed by this component.
        ///
        /// @return Flattened full-coordinate indices of dependent or fixed components, int64.
        torch::Tensor get_output_dofs() const override;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_runtime Calculation runtime resolving geometry, named targets and global indices.
        void update(const AssemblyRuntime &p_runtime) override;

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Boolean independent-coordinate mask, modified at component-owned indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Reconstructs dependent displacements from the driving coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Full displacements with the rigid-coupling dependent values reconstructed.
        torch::Tensor modify_RGC(const torch::Tensor &p_rgc) const override;

        /// Pulls residual and tangent contributions back to the driving coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @param[in,out] p_force Full residual, modified by the kinematic pullback.
        /// @param[in,out] p_indices COO row and column indices [2,nnz], undefined for a force-only pullback.
        /// @param[in,out] p_values COO tangent entries [nnz], modified by the kinematic pullback.
        void modify_R_K(const torch::Tensor &p_rgc, torch::Tensor &p_force, torch::Tensor &p_indices,
                        torch::Tensor &p_values) const override;
    };
}  // namespace torchfea
