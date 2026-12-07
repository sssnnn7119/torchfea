#include "model/elements/materials/linear.h"
#include <torch/library.h>
#include "model/elements/materials/hyperelastic.h"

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
            return LinearElastic(p_lambda, p_mu, LinearElastic::Parameters::lame).strain_energy_density_C3(p_f);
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
            return LinearElastic(p_lambda, p_mu, LinearElastic::Parameters::lame).material_Constitutive_C3(p_f);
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

    namespace
    {
        using OptionalTensor = std::optional<Tensor>;
        /// Resolves a material name to its constitutive law.
        ///
        /// @param[in] law Selected isotropic constitutive law.
        /// @return Material name to its constitutive law.
        IsotropicLaw material_law(int64_t law)
        {
            TORCH_CHECK_VALUE(law >= 0 && law <= static_cast<int64_t>(IsotropicLaw::Ogden),
                              "Unknown isotropic material law");
            return static_cast<IsotropicLaw>(law);
        }

        /// Evaluates the strain or potential energy for the supplied state.
        ///
        /// @param[in] F Deformation gradient at each integration point.
        /// @param[in] parameters Parameters in the order required by the constitutive law.
        /// @param[in] law Selected isotropic constitutive law.
        /// @param[in] J Determinant of the deformation gradient.
        /// @return Strain or potential energy for the supplied state.
        Tensor energy(const Tensor &F, at::TensorList parameters, int64_t law, const OptionalTensor &J)
        {
            return make_isotropic_material(material_law(law), parameters)->strain_energy_density_C3(F, J);
        }

        /// Computes the stress and constitutive tangent.
        ///
        /// @param[in] F Deformation gradient at each integration point.
        /// @param[in] parameters Parameters in the order required by the constitutive law.
        /// @param[in] law Selected isotropic constitutive law.
        /// @param[in] J Determinant of the deformation gradient.
        /// @param[in] invF Inverse deformation gradient.
        /// @return Stress and tangent tensors.
        std::tuple<Tensor, Tensor> constitutive(const Tensor &F, at::TensorList parameters, int64_t law,
                                                const OptionalTensor &J, const OptionalTensor &invF)
        {
            return make_isotropic_material(material_law(law), parameters)->material_Constitutive_C3(F, J, invF);
        }

        /// Evaluates the energy density of either Neo-Hookean model.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus.
        /// @param[in] p_logarithmic Selects the logarithmic volumetric law.
        /// @return Strain energy density.
        Tensor neo_hookean_energy(const Tensor &p_gradient, const Tensor &p_mu, const Tensor &p_kappa,
                                  bool p_logarithmic)
        {
            if (p_logarithmic)
                return NeoHookeanLnJ(p_mu, p_kappa).strain_energy_density_C3(p_gradient);
            return NeoHookean(p_mu, p_kappa).strain_energy_density_C3(p_gradient);
        }

        /// Evaluates the constitutive fields of either Neo-Hookean model.
        /// @param[in] p_gradient Deformation gradients in quadrature and cell order.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus.
        /// @param[in] p_logarithmic Selects the logarithmic volumetric law.
        /// @param[in] p_determinant Optional determinant.
        /// @param[in] p_isochoric_scale Optional isochoric scaling.
        /// @param[in] p_inverse Optional inverse deformation gradient.
        /// @param[in] p_first_invariant Optional first isochoric invariant.
        /// @return Stress and tangent in the editable element convention.
        std::tuple<Tensor, Tensor> neo_hookean_constitutive(const Tensor &p_gradient, const Tensor &p_mu,
                                                            const Tensor &p_kappa, bool p_logarithmic,
                                                            const OptionalTensor &p_determinant,
                                                            const OptionalTensor &p_isochoric_scale,
                                                            const OptionalTensor &p_inverse,
                                                            const OptionalTensor &p_first_invariant)
        {
            if (p_logarithmic)
                return NeoHookeanLnJ(p_mu, p_kappa).material_Constitutive_C3(p_gradient, p_determinant, p_isochoric_scale,
                                                               p_inverse, p_first_invariant);
            return NeoHookean(p_mu, p_kappa).material_Constitutive_C3(p_gradient, p_determinant, p_isochoric_scale,
                                                        p_inverse, p_first_invariant);
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("isotropic_energy(Tensor F, Tensor[] parameters, int law, Tensor? J=None) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(energy)));
            m.def("isotropic_constitutive(Tensor F, Tensor[] parameters, int law, Tensor? J=None, Tensor? "
                  "invF=None) -> (Tensor, Tensor)",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(constitutive)));
            m.def("neo_energy(Tensor F, Tensor mu, Tensor kappa, bool logarithmic) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(neo_hookean_energy)));
            m.def("neo_constitutive(Tensor F, Tensor mu, Tensor kappa, bool logarithmic, Tensor? J=None, "
                  "Tensor? Jneg=None, Tensor? invF=None, Tensor? I1=None) -> (Tensor, Tensor)",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(neo_hookean_constitutive)));
        }
    } // namespace
} // namespace torchfea
