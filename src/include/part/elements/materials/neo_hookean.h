#pragma once

#include "part/elements/materials/base.h"

#include <memory>
#include <optional>
#include <utility>

namespace torchfea
{
    /// Definition of the compressible isochoric Neo-Hookean material.
    struct NeoHookeanDefinition final : ComponentDefinition
    {
    };

    /// Differentiable shear and bulk moduli in the model's stress units.
    struct NeoHookeanParameters final : ComponentParameters
    {
        /// Copies the moduli into independent parameter storage, retaining their graphs.
        ///
        /// @param[in] p_mu Positive shear modulus, scalar or broadcastable to [element,quadrature].
        /// @param[in] p_kappa Positive bulk modulus with the same broadcasting convention.
        NeoHookeanParameters(const torch::Tensor &p_mu, const torch::Tensor &p_kappa)
            : m_mu(_clone_tensor(p_mu)), m_kappa(_clone_tensor(p_kappa))
        {
        }

        /// Copies both parameter fields into independent graph-connected storage.
        ///
        /// @return Independent shear and bulk modulus tensors.
        NeoHookeanParameters clone() const
        {
            return NeoHookeanParameters(this->m_mu, this->m_kappa);
        }

        torch::Tensor m_mu;     ///< Shear modulus, scalar or [element,quadrature]-broadcastable.
        torch::Tensor m_kappa;  ///< Bulk modulus, scalar or [element,quadrature]-broadcastable.
    };

    /// Prepared Neo-Hookean energy, first Piola stress and consistent tangent calculations.
    class NeoHookeanRuntime final : public MaterialsBaseRuntime
    {
    public:
        torch::Tensor m_mu;     ///< Independent prepared shear modulus retaining its input graph.
        torch::Tensor m_kappa;  ///< Independent prepared bulk modulus retaining its input graph.

        /// Copies the material inputs to the calculation device.
        ///
        /// @param[in] p_parameters Floating shear and bulk modulus inputs.
        /// @param[in] p_device Calculation device; omission uses the shear modulus input device.
        void update(const NeoHookeanParameters &p_parameters, std::optional<torch::Device> p_device = {});

        /// Evaluates the original isochoric and volumetric energy density.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3] with positive determinants.
        /// @return Energy densities [element,quadrature] retaining deformation and parameter graphs.
        torch::Tensor strain_energy_density_C3(const torch::Tensor &p_F) const override;

        /// Evaluates the original analytical constitutive law in the runtime's index convention.
        ///
        /// @param[in] p_F Deformation gradients [element,quadrature,3,3] with positive determinants.
        /// @param[in] p_tangent Whether to compute the consistent tangent.
        /// @return First Piola stress [e,q,i,J] and optional derivative [e,q,i,J,k,L].
        std::pair<torch::Tensor, torch::Tensor> material_Constitutive_C3(const torch::Tensor &p_F,
                                                                         bool p_tangent) const override;
    };

    /// Model inputs for the original compressible Neo-Hookean constitutive law.
    class NeoHookean final
        : public TypedComponent<NeoHookeanDefinition, NeoHookeanParameters, NeoHookeanRuntime, MaterialsBase>
    {
    public:
        using TypedComponent::TypedComponent;

        /// Prepares an independently owned constitutive snapshot for an element runtime.
        ///
        /// @param[in] p_device Device on which the runtime copies are prepared.
        /// @return Read-only material runtime retaining the original parameter graphs.
        std::shared_ptr<const MaterialsBaseRuntime> build_runtime(torch::Device p_device) const override;

        /// Refreshes the runtime moduli from the model parameters.
        ///
        /// @param[in] p_device Calculation device; omission uses the shear modulus input device.
        void update(std::optional<torch::Device> p_device = {});
    };
}  // namespace torchfea
