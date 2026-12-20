#pragma once

#include "tensor.hpp"

namespace torchfea::api
{
    /// Constitutive law and its differentiable parameters.
    class MaterialDefinition
        : public detail::Handle<torchfea_handle_material_definition, torchfea_destroy_MaterialDefinition>
    {
    public:
        using Handle::Handle;

        /// Wrap a material with a final integration point multiplier.
        /// @param[in] p_material Constitutive law retained by the wrapper.
        /// @param[in] p_material_ratio Final multipliers in [0,1], scalar, [E,1] or [E,Q].
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition weighted_material(const MaterialDefinition &p_material,
                                                                  const Tensor &p_material_ratio)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_WeightedMaterialDefinition, p_material.get(), p_material_ratio.get()));
        }

        /// Read the wrapped material definition.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] MaterialDefinition get_material() const
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_function_WeightedMaterialDefinition_get_material, this->get()));
        }

        /// Read material ratio from WeightedMaterialDefinition.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_material_ratio() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_WeightedMaterialDefinition_get_material_ratio, this->get()));
        }

        /// Defines a LinearElastic material.
        /// @param[in] p_young Young modulus, scalar or per integration point.
        /// @param[in] p_poisson Poisson ratio, scalar or per integration point.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition linear_elastic(const Tensor &p_young, const Tensor &p_poisson)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_LinearElasticDefinition, p_young.get(), p_poisson.get()));
        }

        /// Defines a NeoHookean material.
        /// @param[in] p_mu Shear modulus, scalar or per integration point.
        /// @param[in] p_kappa Bulk modulus, scalar or per integration point.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition neo_hookean(const Tensor &p_mu, const Tensor &p_kappa)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_NeoHookeanDefinition, p_mu.get(), p_kappa.get()));
        }

        /// Defines a NeoHookeanLnJ material.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_kappa Bulk modulus, scalar or per integration point.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition neo_hookean_lnj(const Tensor &p_mu, const Tensor &p_kappa)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_NeoHookeanLnJDefinition, p_mu.get(), p_kappa.get()));
        }

        /// Defines a MooneyRivlin material.
        /// @param[in] p_c10 First invariant coefficient.
        /// @param[in] p_c01 Second invariant coefficient.
        /// @param[in] p_kappa Bulk modulus, scalar or per integration point.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition mooney_rivlin(const Tensor &p_c10, const Tensor &p_c01,
                                                              const Tensor &p_kappa)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_MooneyRivlinDefinition, p_c10.get(), p_c01.get(), p_kappa.get()));
        }

        /// Defines a Yeoh material.
        /// @param[in] p_c1 Linear coefficient.
        /// @param[in] p_c2 Quadratic coefficient.
        /// @param[in] p_c3 Cubic coefficient.
        /// @param[in] p_kappa Bulk modulus, scalar or per integration point.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition yeoh(const Tensor &p_c1, const Tensor &p_c2, const Tensor &p_c3,
                                                     const Tensor &p_kappa)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_YeohDefinition, p_c1.get(), p_c2.get(), p_c3.get(), p_kappa.get()));
        }

        /// Defines a Gent material.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_Jm Limiting first invariant increment.
        /// @param[in] p_kappa Bulk modulus, scalar or per integration point.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition gent(const Tensor &p_mu, const Tensor &p_Jm, const Tensor &p_kappa)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_GentDefinition, p_mu.get(), p_Jm.get(), p_kappa.get()));
        }

        /// Defines an ArrudaBoyce material.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_N Number of chain segments.
        /// @param[in] p_kappa Bulk modulus, scalar or per integration point.
        /// @param[in] p_abaqus_volume Use Abaqus volume energy when nonzero, quadratic otherwise.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition arruda_boyce(const Tensor &p_mu, const Tensor &p_N,
                                                             const Tensor &p_kappa, bool p_abaqus_volume)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_ArrudaBoyceDefinition, p_mu.get(), p_N.get(), p_kappa.get(), p_abaqus_volume));
        }

        /// Queries the Arruda-Boyce volume law.
        /// @return True when the queried condition holds.
        [[nodiscard]] bool get_arruda_boyce_abaqus_volume() const
        {
            return detail::output<std::int32_t>(torchfea_function_ArrudaBoyceDefinition_get_abaqus_volume,
                                                this->get()) != 0;
        }

        /// Defines an Ogden material.
        /// @param[in] p_mu Shear modulus.
        /// @param[in] p_alpha Ogden exponents.
        /// @param[in] p_kappa Bulk modulus, scalar or per integration point.
        /// @return An owned MaterialDefinition handle.
        [[nodiscard]] static MaterialDefinition ogden(const Tensor &p_mu, const Tensor &p_alpha, const Tensor &p_kappa)
        {
            return MaterialDefinition(detail::output<torchfea_handle_material_definition *>(
                torchfea_create_OgdenDefinition, p_mu.get(), p_alpha.get(), p_kappa.get()));
        }

        /// Reports the concrete built-in material class for an imported or constructed definition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_type() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_MaterialDefinition_get_type, this->get()));
        }

        /// Reads young from LinearElasticDefinition.
        /// @return Linear elastic young tensor.
        [[nodiscard]] Tensor get_linear_elastic_young() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_LinearElasticDefinition_get_young,
                                                                   this->get()));
        }

        /// Reads poisson from LinearElasticDefinition.
        /// @return Linear elastic poisson tensor.
        [[nodiscard]] Tensor get_linear_elastic_poisson() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_LinearElasticDefinition_get_poisson, this->get()));
        }

        /// Reads mu from NeoHookeanDefinition.
        /// @return Neo hookean mu tensor.
        [[nodiscard]] Tensor get_neo_hookean_mu() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookeanDefinition_get_mu, this->get()));
        }

        /// Reads kappa from NeoHookeanDefinition.
        /// @return Neo hookean kappa tensor.
        [[nodiscard]] Tensor get_neo_hookean_kappa() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookeanDefinition_get_kappa,
                                                                   this->get()));
        }

        /// Reads mu from NeoHookeanLnJDefinition.
        /// @return Neo hookean lnj mu tensor.
        [[nodiscard]] Tensor get_neo_hookean_lnj_mu() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookeanLnJDefinition_get_mu,
                                                                   this->get()));
        }

        /// Reads kappa from NeoHookeanLnJDefinition.
        /// @return Neo hookean lnj kappa tensor.
        [[nodiscard]] Tensor get_neo_hookean_lnj_kappa() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookeanLnJDefinition_get_kappa,
                                                                   this->get()));
        }

        /// Reads c10 from MooneyRivlinDefinition.
        /// @return Mooney rivlin c10 tensor.
        [[nodiscard]] Tensor get_mooney_rivlin_c10() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_MooneyRivlinDefinition_get_c10,
                                                                   this->get()));
        }

        /// Reads c01 from MooneyRivlinDefinition.
        /// @return Mooney rivlin c01 tensor.
        [[nodiscard]] Tensor get_mooney_rivlin_c01() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_MooneyRivlinDefinition_get_c01,
                                                                   this->get()));
        }

        /// Reads kappa from MooneyRivlinDefinition.
        /// @return Mooney rivlin kappa tensor.
        [[nodiscard]] Tensor get_mooney_rivlin_kappa() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_MooneyRivlinDefinition_get_kappa,
                                                                   this->get()));
        }

        /// Reads c1 from YeohDefinition.
        /// @return Yeoh c1 tensor.
        [[nodiscard]] Tensor get_yeoh_c1() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_YeohDefinition_get_c1, this->get()));
        }

        /// Reads c2 from YeohDefinition.
        /// @return Yeoh c2 tensor.
        [[nodiscard]] Tensor get_yeoh_c2() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_YeohDefinition_get_c2, this->get()));
        }

        /// Reads c3 from YeohDefinition.
        /// @return Yeoh c3 tensor.
        [[nodiscard]] Tensor get_yeoh_c3() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_YeohDefinition_get_c3, this->get()));
        }

        /// Reads kappa from YeohDefinition.
        /// @return Yeoh kappa tensor.
        [[nodiscard]] Tensor get_yeoh_kappa() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_YeohDefinition_get_kappa, this->get()));
        }

        /// Reads mu from GentDefinition.
        /// @return Gent mu tensor.
        [[nodiscard]] Tensor get_gent_mu() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_GentDefinition_get_mu, this->get()));
        }

        /// Reads Jm from GentDefinition.
        /// @return Gent jm tensor.
        [[nodiscard]] Tensor get_gent_jm() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_GentDefinition_get_jm, this->get()));
        }

        /// Reads kappa from GentDefinition.
        /// @return Gent kappa tensor.
        [[nodiscard]] Tensor get_gent_kappa() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_GentDefinition_get_kappa, this->get()));
        }

        /// Reads mu from ArrudaBoyceDefinition.
        /// @return Arruda boyce mu tensor.
        [[nodiscard]] Tensor get_arruda_boyce_mu() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_ArrudaBoyceDefinition_get_mu, this->get()));
        }

        /// Reads N from ArrudaBoyceDefinition.
        /// @return Arruda boyce n tensor.
        [[nodiscard]] Tensor get_arruda_boyce_n() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_ArrudaBoyceDefinition_get_n, this->get()));
        }

        /// Reads kappa from ArrudaBoyceDefinition.
        /// @return Arruda boyce kappa tensor.
        [[nodiscard]] Tensor get_arruda_boyce_kappa() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_ArrudaBoyceDefinition_get_kappa,
                                                                   this->get()));
        }

        /// Reads mu from OgdenDefinition.
        /// @return Ogden mu tensor.
        [[nodiscard]] Tensor get_ogden_mu() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_OgdenDefinition_get_mu, this->get()));
        }

        /// Reads alpha from OgdenDefinition.
        /// @return Ogden alpha tensor.
        [[nodiscard]] Tensor get_ogden_alpha() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_OgdenDefinition_get_alpha, this->get()));
        }

        /// Reads kappa from OgdenDefinition.
        /// @return Ogden kappa tensor.
        [[nodiscard]] Tensor get_ogden_kappa() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_OgdenDefinition_get_kappa, this->get()));
        }
    };

    /// Independent element energy contribution.
    class ElementEnergyDefinition
        : public detail::Handle<torchfea_handle_element_energy_definition, torchfea_destroy_ElementEnergyDefinition>
    {
    public:
        using Handle::Handle;

        /// Identify the concrete energy law.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_type() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ElementEnergyDefinition_get_type, this->get()));
        }

        /// Define skew-gradient stabilization.
        /// @param[in] p_penalty_factor Nonnegative coefficients, scalar, [E,1] or [E,Q].
        /// @return An owned ElementEnergyDefinition handle.
        [[nodiscard]] static ElementEnergyDefinition f_skew_penalty(const Tensor &p_penalty_factor)
        {
            return ElementEnergyDefinition(detail::output<torchfea_handle_element_energy_definition *>(
                torchfea_create_FSkewPenaltyDefinition, p_penalty_factor.get()));
        }

        /// Read penalty factor from FSkewPenaltyDefinition.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_penalty_factor() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_FSkewPenaltyDefinition_get_penalty_factor, this->get()));
        }
    };
}
