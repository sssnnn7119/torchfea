#pragma once
#include "model/elements/materials/base.h"

namespace torchfea
{
    /// Computes the finite-strain Saint Venant–Kirchhoff response.
    class LinearElastic final : public Materials_Base
    {
      public:
        /// Returns the original elastic constants and derived Lame parameters.
        Fields _serialize() const override
        {
            return {{"type", int64_t{2}}, {"E", this->m_E}, {"nu", this->m_nu},
                    {"lambda_", this->m_lambda}, {"mu", this->m_mu}};
        }
        enum class Parameters
        {
            young_poisson,
            lame
        };
        /// Retains an isotropic pair in the selected parameterization.
        /// @param[in] p_first Young's modulus or the first Lamé parameter.
        /// @param[in] p_second Poisson's ratio or the shear modulus.
        /// @param[in] p_parameters Interpretation of the supplied parameter pair.
        /// @param[in] p_cell_parameters Whether the parameters are indexed by cell.
        LinearElastic(const Tensor &p_first, const Tensor &p_second,
                      Parameters p_parameters = Parameters::young_poisson, bool p_cell_parameters = false);
        /// Computes the strain energy density at each quadrature point.
        /// @param[in] p_F Deformation gradients [quadrature, cell, spatial, reference].
        /// @return Energy density at each quadrature point and cell.
        Tensor strain_energy_density_C3(const Tensor &p_F) const;
        /// Computes the transposed first Piola stress and its consistent tangent.
        /// @param[in] p_F Deformation gradients [quadrature, cell, spatial, reference].
        /// @return Stress and tangent in the editable element convention.
        std::tuple<Tensor, Tensor> material_Constitutive_C3(const Tensor &p_F) const;

        /// Converts isotropic elastic constants to the Lamé parameters.
        /// @param[in] p_young Young's modulus at each material point.
        /// @param[in] p_poisson Poisson's ratio, broadcastable with Young's modulus.
        /// @return First Lamé parameter and shear modulus, in that order.
        static std::tuple<Tensor, Tensor> lame_parameters(const Tensor &p_young, const Tensor &p_poisson);

      private:
        Parameters m_parameterization;
        Tensor m_E, m_nu, m_lambda, m_mu;
        /// Selects the parameterization supplied by the native mesh adapter.
        std::vector<Tensor> _parameter_tensors() const override
        {
            return this->m_parameterization == Parameters::lame ? std::vector<Tensor>{this->m_lambda, this->m_mu}
                                                               : std::vector<Tensor>{this->m_E, this->m_nu};
        }

        /// Selects the supplied parameters and evaluates the requested material fields.
        /// @param[in] p_F Deformation gradients in quadrature and cell order.
        /// @param[in] p_parameters Pair of parameter fields for this batch.
        /// @param[in] p_derivatives Requests first Piola stress.
        /// @param[in] p_tangent Requests the material tangent.
        /// @return Energy density, stress and tangent in the solid integration convention.
        MaterialResponse evaluate_field(const Tensor &p_F, at::TensorList p_parameters,
                                        bool p_derivatives, bool p_tangent) const override;

        /// Evaluates the Saint Venant--Kirchhoff law with the same finite-strain kinematics as LinearElastic.
        ///
        /// @param[in] p_F Transposed deformation gradients [cell, reference axis, spatial axis].
        /// @param[in] p_lambda First Lamé parameter per cell.
        /// @param[in] p_mu Shear modulus per cell.
        /// @param[in] p_derivatives Requests the first Piola stress.
        /// @param[in] p_tangent Requests the analytic derivative of the stress.
        /// @return Saint Venant--Kirchhoff law with the same finite-strain kinematics as LinearElastic.
        static MaterialResponse response_kernel(const Tensor &p_F, const Tensor &p_lambda,
                                                const Tensor &p_mu, bool p_derivatives, bool p_tangent);
    };
} // namespace torchfea
