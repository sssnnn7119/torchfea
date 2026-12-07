#include "model/elements/material_region.h"
#include "model/elements/materials/linear.h"
#include "bindings/definition_initialization.h"
#include "bindings/definition_fields.h"
#include <map>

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
}
