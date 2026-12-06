#include "model/elements/materials/linear.h"
#include <torch/library.h>
namespace torchfea
{
    namespace
    {
        /// Evaluates the linear-elastic energy density.
        ///
        /// @param[in] p_f Deformation gradient.
        /// @param[in] p_lambda First Lamé parameter.
        /// @param[in] p_mu Shear modulus of the material.
        /// @return Linear-elastic energy density.
        Tensor linear_energy(const Tensor &p_f, const Tensor &p_lambda, const Tensor &p_mu)
        {
            return LinearElastic(p_lambda, p_mu, LinearElastic::Parameters::lame).strain_energy_density(p_f);
        }

        /// Computes the linear-elastic stress and material tangent.
        ///
        /// @param[in] p_f Deformation gradient.
        /// @param[in] p_lambda First Lamé parameter.
        /// @param[in] p_mu Shear modulus of the material.
        /// @return Stress and tangent tensors.
        std::tuple<Tensor, Tensor> linear_constitutive(const Tensor &p_f, const Tensor &p_lambda,
                                                       const Tensor &p_mu)
        {
            return LinearElastic(p_lambda, p_mu, LinearElastic::Parameters::lame).constitutive(p_f);
        }
        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("lame_parameters",torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd,TORCH_FN(LinearElastic::lame_parameters)));
            m.def("linear_elastic_energy(Tensor F, Tensor lame_lambda, Tensor mu) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(linear_energy)));
            m.def(
                "linear_elastic_constitutive(Tensor F, Tensor lame_lambda, Tensor mu) -> (Tensor, Tensor)",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(linear_constitutive)));
        }
    } // namespace
} // namespace torchfea
