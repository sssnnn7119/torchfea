#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <optional>
#include <utility>

namespace torchfea
{
    /// Topology of an isotropic linear elastic material.
    struct LinearElasticDefinition final : ComponentDefinition
    {
    };

    /// Independently differentiable elastic constants.
    struct LinearElasticParameters final : ComponentParameters
    {
        /// Copies independently differentiable elastic constants into isolated storage.
        ///
        /// @param[in] p_E Young's modulus, scalar or broadcastable to [element,quadrature].
        /// @param[in] p_nu Poisson's ratio with the same broadcast convention.
        LinearElasticParameters(const torch::Tensor &p_E, const torch::Tensor &p_nu)
            : m_E(_clone_tensor(p_E)), m_nu(_clone_tensor(p_nu))
        {
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent elastic constants retaining their autograd graphs.
        LinearElasticParameters clone() const
        {
            return LinearElasticParameters(this->m_E, this->m_nu);
        }
        torch::Tensor m_E;   ///< Young's modulus, scalar or [element,quadrature]-broadcastable.
        torch::Tensor m_nu;  ///< Poisson's ratio, scalar or [element,quadrature]-broadcastable.
    };

    /// Standalone Saint Venant-Kirchhoff constitutive calculations and their prepared elastic constants.
    class LinearElasticRuntime final : public MaterialsBaseRuntime
    {
    public:
        torch::Tensor m_E;   ///< Floating runtime Young's modulus, scalar or [e,q]-broadcastable, with graph.
        torch::Tensor m_nu;  ///< Floating runtime Poisson's ratio, scalar or [e,q]-broadcastable, with graph.

        /// Copies material inputs into independent constitutive calculation storage.
        ///
        /// @param[in] p_parameters Elastic input tensors copied with their autograd graphs.
        /// @param[in] p_device Calculation device; omission uses the Young's modulus input device.
        void update(const LinearElasticParameters &p_parameters, std::optional<torch::Device> p_device = {});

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
    };

    /// Saint Venant–Kirchhoff solid with Green–Lagrange strain.
    class LinearElastic final : public TypedComponent<LinearElasticDefinition, LinearElasticParameters,
                                                      LinearElasticRuntime, MaterialsBase>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Constructs an independent constitutive calculation object retaining its input graphs.
        ///
        /// @param[in] p_device Device on which the material runtime copies are prepared.
        /// @return Prepared material calculation object retaining the original parameter graphs.
        std::shared_ptr<const MaterialsBaseRuntime> build_runtime(torch::Device p_device) const override;

        /// Copies the elastic inputs into independent runtime storage without changing constitutive formulas.
        ///
        /// @param[in] p_device Calculation device; omission uses the Young's modulus input device.
        void update(std::optional<torch::Device> p_device = {});
    };
}  // namespace torchfea
