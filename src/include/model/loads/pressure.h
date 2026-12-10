#pragma once
#include "model/loads/base.h"

namespace torchfea
{
    /// Selects an oriented surface of an instance.
    struct PressureDefinition final : LoadDefinition
    {
        /// @param[in] p_instance_name Registered instance.
        /// @param[in] p_surface_name Registered triangular surface.
        PressureDefinition(std::string p_instance_name, std::string p_surface_name)
            : m_instance_name(std::move(p_instance_name)), m_surface_name(std::move(p_surface_name))
        {
        }
        std::string m_instance_name;  ///< Target instance.
        std::string m_surface_name;   ///< Face set on its part.
        std::unique_ptr<BaseLoad> build() const override;
    };
    /// Uniform follower pressure.
    struct PressureParameters final : LoadParameters
    {
        /// @param[in] p_pressure Scalar pressure tensor.
        explicit PressureParameters(torch::Tensor p_pressure = {}) : m_pressure(std::move(p_pressure))
        {
        }
        torch::Tensor m_pressure;  ///< Positive inward pressure.
    };
    /// Pressure potential and its first two derivatives on oriented faces.
    class Pressure final : public TypedComponent<PressureDefinition, PressureParameters, BaseLoad>
    {
    public:
        using TypedComponent::TypedComponent;
        void update(const Assembler &p_assembler) override;
        void set_required_DoFs(torch::Tensor &p_mask) const override;
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;
        ForceContribution get_force(const torch::Tensor &p_rgc) const override;
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override;
        std::shared_ptr<const LoadParameters> interpolate_parameters(const LoadParameters *p_start,
                                                                     const LoadParameters &p_target,
                                                                     double p_alpha) const override;

    private:
        struct Runtime
        {
            torch::Tensor m_nodes;            ///< Reference triangles [face,3,xyz].
            torch::Tensor m_tangent_indices;  ///< Cached full tangent indices [2,nnz].
            torch::Tensor m_indices;          ///< Full coordinate indices [face,3,xyz].
        };
        Runtime m_runtime;  ///< Surface geometry and force indices.
        torch::Tensor _positions(const torch::Tensor &p_rgc) const;
    };
}  // namespace torchfea
