#pragma once

#include "model/loads/base.h"

#include <memory>
#include <string>
#include <utility>

namespace torchfea
{
    /// Selects an oriented surface of an instance.
    struct PressureDefinition final : LoadDefinition
    {
        /// Selects an oriented triangular surface for a pressure load.
        ///
        /// @param[in] p_instance_name Registered instance.
        /// @param[in] p_surface_name Registered triangular surface.
        PressureDefinition(std::string p_instance_name, std::string p_surface_name)
            : m_instance_name(std::move(p_instance_name)), m_surface_name(std::move(p_surface_name))
        {
        }
        std::string m_instance_name;  ///< Target instance.
        std::string m_surface_name;   ///< Face set on its part.
        /// Constructs a fresh unbound calculation component from this definition.
        ///
        /// @return New independently owned component with unresolved runtime references.
        std::unique_ptr<BaseLoad> build() const override;
    };

    /// Uniform follower pressure.
    struct PressureParameters final : LoadParameters
    {
        /// Copies the optional pressure magnitude into isolated storage.
        ///
        /// @param[in] p_pressure Scalar pressure tensor.
        explicit PressureParameters(const torch::Tensor &p_pressure = {})
            : m_pressure(_clone_tensor(p_pressure))
        {
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent pressure magnitude retaining its autograd graph.
        PressureParameters clone() const
        {
            return PressureParameters(this->m_pressure);
        }
        torch::Tensor m_pressure;  ///< Positive inward pressure.
    };

    /// Surface geometry and force indices owned by one pressure calculation component.
    struct PressureRuntime
    {
        torch::Tensor m_nodes;            ///< Reference triangles [face,3,xyz].
        torch::Tensor m_tangent_indices;  ///< Cached full tangent indices [2,nnz].
        torch::Tensor m_indices;          ///< Full coordinate indices [face,3,xyz].
    };

    /// Pressure potential and its first two derivatives on oriented faces.
    class Pressure final
        : public TypedComponent<PressureDefinition, PressureParameters, PressureRuntime, BaseLoad>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Refreshes geometry, named references and caches for this component.
        ///
        /// @param[in] p_assembler Calculation runtime resolving geometry, named targets and global indices.
        void update(const Assembler &p_assembler) override;

        /// Updates the independent-coordinate requirements of this component.
        ///
        /// @param[in,out] p_mask Boolean independent-coordinate mask, modified at component-owned indices.
        void set_required_DoFs(torch::Tensor &p_mask) const override;

        /// Evaluates the potential energy of this component.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Scalar component potential energy retaining its design-input graph.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Evaluates this component's force entries in full coordinates.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Unassembled force indices and values in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;

        /// Evaluates force and its consistent full-coordinate tangent together.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Force entries and COO tangent coefficients from the same configuration.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;

        /// Interpolates absolute load parameters from the parent to the target condition.
        ///
        /// @param[in] p_start Parent load parameters, null for a root loading step.
        /// @param[in] p_target Absolute target load parameters of the same concrete load type.
        /// @param[in] p_alpha Absolute parent-to-target continuation fraction in [0,1].
        /// @return Graph-connected current load parameters in an independently owned record.
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

    private:
        /// Reconstructs the current positions of the pressure triangles.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the runtime device, float64.
        /// @return Current triangle coordinates [face,3,3], retaining input graphs.
        torch::Tensor _positions(const torch::Tensor &p_rgc) const;
    };
}  // namespace torchfea
