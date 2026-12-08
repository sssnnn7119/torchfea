#include "bindings/definition_initialization.h"
#include "model/elements/materials/linear.h"
#include <map>
#include <torch/library.h>
#include "model/elements/materials/hyperelastic.h"

namespace torchfea
{
    namespace
    {
        /// Wraps scalar material coefficients in a row while retaining tensor shapes and gradients.
        at::Tensor material_parameter(const c10::IValue &p_value)
        {
            return p_value.isTensor()
                       ? p_value.toTensor().cpu()
                       : numeric_tensor(p_value, c10::get_default_dtype_as_scalartype()).unsqueeze(0);
        }
    }

    c10::IValue neo_parameter(const c10::IValue &p_value)
    {
        return p_value.isDouble() ? c10::IValue(at::tensor({p_value.toDouble()}, at::kFloat)) : p_value;
    }

    void initialize_neo_hookean(DefinitionFields &p_fields, const c10::IValue &p_mu,
                                const c10::IValue &p_kappa)
    {
        p_fields.write(&MaterialMembers::m_type, 1);
        p_fields.write(&MaterialMembers::m_neo_hookean_mu, neo_parameter(p_mu));
        p_fields.write(&MaterialMembers::m_neo_hookean_kappa, neo_parameter(p_kappa));
    }

    void initialize_linear_elastic(DefinitionFields &p_fields, const c10::IValue &p_young,
                                   const c10::IValue &p_nu)
    {
        const auto young = material_parameter(p_young), poisson = material_parameter(p_nu);
        const auto [lambda, mu] = LinearElastic::lame_parameters(young, poisson);
        p_fields.write(&MaterialMembers::m_type, 2);
        p_fields.write(&MaterialMembers::m_e, young);
        p_fields.write(&MaterialMembers::m_nu, poisson);
        p_fields.write(&MaterialMembers::m_lambda, lambda);
        p_fields.write(&MaterialMembers::m_mu, mu);
    }

    void initialize_mooney_rivlin(DefinitionFields &p_fields, const c10::IValue &p_c10,
                                  const c10::IValue &p_c01, const c10::IValue &p_kappa)
    {
        p_fields.write(&MaterialMembers::m_c10, material_parameter(p_c10));
        p_fields.write(&MaterialMembers::m_c01, material_parameter(p_c01));
        p_fields.write(&MaterialMembers::m_kappa, material_parameter(p_kappa));
    }

    void initialize_yeoh(DefinitionFields &p_fields, const c10::IValue &p_c1, const c10::IValue &p_c2,
                         const c10::IValue &p_c3, const c10::IValue &p_kappa)
    {
        p_fields.write(&MaterialMembers::m_c1, material_parameter(p_c1));
        p_fields.write(&MaterialMembers::m_c2, material_parameter(p_c2));
        p_fields.write(&MaterialMembers::m_c3, material_parameter(p_c3));
        p_fields.write(&MaterialMembers::m_kappa, material_parameter(p_kappa));
    }

    void initialize_gent(DefinitionFields &p_fields, const c10::IValue &p_mu, const c10::IValue &p_limit,
                         const c10::IValue &p_kappa)
    {
        p_fields.write(&MaterialMembers::m_mu, material_parameter(p_mu));
        p_fields.write(&MaterialMembers::m_jm, material_parameter(p_limit));
        p_fields.write(&MaterialMembers::m_kappa, material_parameter(p_kappa));
    }

    void initialize_arruda_boyce(DefinitionFields &p_fields, const c10::IValue &p_mu,
                                 const c10::IValue &p_chain_segments, const c10::IValue &p_kappa)
    {
        p_fields.write(&MaterialMembers::m_mu, material_parameter(p_mu));
        p_fields.write(&MaterialMembers::m_n, material_parameter(p_chain_segments));
        p_fields.write(&MaterialMembers::m_kappa, material_parameter(p_kappa));
    }

    void initialize_ogden(DefinitionFields &p_fields, const c10::IValue &p_mu, const c10::IValue &p_alpha,
                          const c10::IValue &p_kappa)
    {
        const auto mu = material_parameter(p_mu).reshape({-1});
        const auto alpha = material_parameter(p_alpha).reshape({-1});
        TORCH_CHECK_VALUE(mu.numel() == alpha.numel(),
                          "Ogden mu and alpha must have the same number of terms");
        TORCH_CHECK_VALUE(!alpha.eq(0).any().item<bool>(), "Ogden alpha terms must be non-zero");
        p_fields.write(&MaterialMembers::m_mu, mu);
        p_fields.write(&MaterialMembers::m_alpha, alpha);
        p_fields.write(&MaterialMembers::m_kappa, material_parameter(p_kappa));
    }

    namespace
    {
        using Parameter = c10::IValue (*)(const DefinitionFields &);

        /// Reads a compile-time selected material coefficient.
        template <auto Member> c10::IValue coefficient(const DefinitionFields &p_material)
        {
            return p_material.read(Member);
        }

        struct ConstitutiveParameters
        {
            DefinitionClass m_owner;
            std::vector<Parameter> m_parameters;
        };

        /// Maps each supported material law to its ordered constitutive arguments.
        const std::map<std::string, ConstitutiveParameters> &parameters()
        {
            using M = MaterialMembers;
            static const std::map<std::string, ConstitutiveParameters> fields{
                {"NeoHookean",
                 {DefinitionClass::NeoHookean,
                  {coefficient<&M::m_neo_hookean_mu>, coefficient<&M::m_neo_hookean_kappa>}}},
                {"NeoHookeanLnJ",
                 {DefinitionClass::NeoHookean,
                  {coefficient<&M::m_neo_hookean_mu>, coefficient<&M::m_neo_hookean_kappa>}}},
                {"LinearElastic",
                 {DefinitionClass::LinearElastic, {coefficient<&M::m_e>, coefficient<&M::m_nu>}}},
                {"MooneyRivlin",
                 {DefinitionClass::MooneyRivlin,
                  {coefficient<&M::m_c10>, coefficient<&M::m_c01>, coefficient<&M::m_kappa>}}},
                {"Yeoh",
                 {DefinitionClass::Yeoh,
                  {coefficient<&M::m_c1>, coefficient<&M::m_c2>, coefficient<&M::m_c3>,
                   coefficient<&M::m_kappa>}}},
                {"Gent",
                 {DefinitionClass::Gent,
                  {coefficient<&M::m_mu>, coefficient<&M::m_jm>, coefficient<&M::m_kappa>}}},
                {"ArrudaBoyce",
                 {DefinitionClass::ArrudaBoyce,
                  {coefficient<&M::m_mu>, coefficient<&M::m_n>, coefficient<&M::m_kappa>}}},
                {"Ogden",
                 {DefinitionClass::Ogden,
                  {coefficient<&M::m_mu>, coefficient<&M::m_alpha>, coefficient<&M::m_kappa>}}},
            };
            return fields;
        }
    }

    std::vector<Tensor> material_parameters(const DefinitionFields &p_material)
    {
        std::vector<Tensor> values;
        for (const auto &[name, law] : parameters())
        {
            if (!p_material.supports(law.m_owner))
                continue;
            for (const auto coefficient : law.m_parameters)
                values.push_back(coefficient(p_material).toTensor());
            return values;
        }
        throw std::invalid_argument("Unknown constitutive law " + p_material.m_type);
    }
    size_t material_parameter_count(const std::string &p_law)
    {
        const auto found = parameters().find(p_law);
        if (found == parameters().end())
            throw std::invalid_argument("Unknown constitutive law " + p_law);
        return found->second.m_parameters.size();
    }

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
        /// @param[in] p_law Selected isotropic constitutive law.
        /// @return Material name to its constitutive law.
        IsotropicLaw material_law(int64_t p_law)
        {
            TORCH_CHECK_VALUE(p_law >= 0 && p_law <= static_cast<int64_t>(IsotropicLaw::Ogden),
                              "Unknown isotropic material law");
            return static_cast<IsotropicLaw>(p_law);
        }

        /// Evaluates the strain or potential energy for the supplied state.
        ///
        /// @param[in] p_F Deformation gradient at each integration point.
        /// @param[in] p_parameters Parameters in the order required by the constitutive law.
        /// @param[in] p_law Selected isotropic constitutive law.
        /// @param[in] p_J Determinant of the deformation gradient.
        /// @return Strain or potential energy for the supplied state.
        Tensor energy(const Tensor &p_F, at::TensorList p_parameters, int64_t p_law, const OptionalTensor &p_J)
        {
            return make_isotropic_material(material_law(p_law), p_parameters)->strain_energy_density_C3(p_F, p_J);
        }

        /// Computes the stress and constitutive tangent.
        ///
        /// @param[in] p_F Deformation gradient at each integration point.
        /// @param[in] p_parameters Parameters in the order required by the constitutive law.
        /// @param[in] p_law Selected isotropic constitutive law.
        /// @param[in] p_J Determinant of the deformation gradient.
        /// @param[in] p_invF Inverse deformation gradient.
        /// @return Stress and tangent tensors.
        std::tuple<Tensor, Tensor> constitutive(const Tensor &p_F, at::TensorList p_parameters, int64_t p_law,
                                                const OptionalTensor &p_J, const OptionalTensor &p_invF)
        {
            return make_isotropic_material(material_law(p_law), p_parameters)->material_Constitutive_C3(p_F, p_J, p_invF);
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
