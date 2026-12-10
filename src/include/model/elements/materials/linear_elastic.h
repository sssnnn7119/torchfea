#pragma once
#include "model/elements/materials/base.h"
namespace torchfea
{
    /// Topology of an isotropic linear elastic material.
    struct LinearElasticDefinition final : ComponentDefinition
    {
    };
    /// Independently differentiable elastic constants.
    struct LinearElasticParameters final : ComponentParameters
    {
        /// @param[in] p_E Young's modulus, scalar or broadcastable to [element, quadrature].
        /// @param[in] p_nu Poisson's ratio with the same broadcast convention.
        LinearElasticParameters(torch::Tensor p_E, torch::Tensor p_nu)
            : m_E(std::move(p_E)), m_nu(std::move(p_nu))
        {
        }
        torch::Tensor m_E;   ///< Young's modulus.
        torch::Tensor m_nu;  ///< Poisson's ratio.
    };
    /// Saint Venant–Kirchhoff solid with Green–Lagrange strain.
    class LinearElastic final
        : public TypedComponent<LinearElasticDefinition, LinearElasticParameters, MaterialsBase>
    {
    public:
        using TypedComponent::TypedComponent;
        std::shared_ptr<const MaterialsBase> build_runtime() const override;
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const override;
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                         bool p_tangent) const override;
    };
}  // namespace torchfea
