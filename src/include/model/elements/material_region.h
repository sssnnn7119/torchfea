#pragma once
#include "utils/tensor.h"

namespace torchfea
{
    class DefinitionFields;
    /// Converts scalar neo-Hookean coefficients using the original float32 representation.
    c10::IValue neo_parameter(const c10::IValue &p_value);
    /// Initializes NeoHookean from its public constructor arguments.
    void initialize_neo_hookean(DefinitionFields &p_fields, const c10::IValue &p_mu,
                                const c10::IValue &p_kappa);
    /// Initializes LinearElastic from its public constructor arguments.
    void initialize_linear_elastic(DefinitionFields &p_fields, const c10::IValue &p_young,
                                   const c10::IValue &p_nu);
    /// Initializes MooneyRivlin from its public constructor arguments.
    void initialize_mooney_rivlin(DefinitionFields &p_fields, const c10::IValue &p_c10,
                                  const c10::IValue &p_c01, const c10::IValue &p_kappa);
    /// Initializes Yeoh from its public constructor arguments.
    void initialize_yeoh(DefinitionFields &p_fields, const c10::IValue &p_c1, const c10::IValue &p_c2,
                         const c10::IValue &p_c3, const c10::IValue &p_kappa);
    /// Initializes Gent from its public constructor arguments.
    void initialize_gent(DefinitionFields &p_fields, const c10::IValue &p_mu, const c10::IValue &p_limit,
                         const c10::IValue &p_kappa);
    /// Initializes ArrudaBoyce from its public constructor arguments.
    void initialize_arruda_boyce(DefinitionFields &p_fields, const c10::IValue &p_mu,
                                 const c10::IValue &p_chain_segments, const c10::IValue &p_kappa);
    /// Initializes Ogden from its public constructor arguments.
    void initialize_ogden(DefinitionFields &p_fields, const c10::IValue &p_mu, const c10::IValue &p_alpha,
                          const c10::IValue &p_kappa);

    /// Collects differentiable parameter tensor handles in constitutive argument order.
    std::vector<Tensor> material_parameters(const DefinitionFields &p_material);
    /// Returns the number of tensor arguments of the named constitutive law.
    ///
    /// @param[in] p_law Selected isotropic constitutive law.
    /// @return Number of tensor arguments of the named constitutive law.
    size_t material_parameter_count(const std::string &p_law);

    /// Stores a material contribution on local rows of a single element type.
    struct MaterialRegion
    {
        std::string m_name;
        std::string m_law;
        std::vector<int32_t> m_rows;
        std::vector<Tensor> m_parameters;
        bool m_whole_block = false;
    };
} // namespace torchfea
