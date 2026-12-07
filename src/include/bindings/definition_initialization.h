#pragma once
#include "bindings/definition_fields.h"

namespace torchfea
{
    /// Initializes inherited defaults for the selected model object's editable definition.
    void initialize_base_members(DefinitionFields &p_fields);
    /// Converts a scalar, sequence or tensor to a CPU tensor using the requested dtype.
    at::Tensor numeric_tensor(const c10::IValue &p_value, at::ScalarType p_dtype);
    /// Assigns optional undeformed reference coordinates on the public CPU device.
    void set_reference_node(DefinitionFields &p_fields, const c10::IValue &p_node);
    /// Initializes ReferencePoint from its public constructor arguments.
    void initialize_reference_point(DefinitionFields &p_fields, const c10::IValue &p_node);
    /// Initializes Instance from its public constructor arguments.
    void initialize_instance(DefinitionFields &p_fields, const std::string &p_part_name,
                             const c10::IValue &p_translation, const c10::IValue &p_rotation);
    /// Initializes _Surfaces from its public constructor arguments.
    void initialize_surfaces(DefinitionFields &p_fields);
    /// Initializes Part from its public constructor arguments.
    void initialize_part(DefinitionFields &p_fields, const at::Tensor &p_nodes);
    /// Initializes BaseElement from its public constructor arguments.
    void initialize_base_element(DefinitionFields &p_fields, const at::Tensor &p_elems_index,
                                 const at::Tensor &p_elems);

    /// Prepares reference element data for the editable part.
    /// @param[in,out] p_part Part whose element blocks receive their reference geometry and indices.
    void prepare_part(DefinitionFields &p_part);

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
    std::vector<at::Tensor> material_parameters(const DefinitionFields &p_material);
    /// Returns the number of tensor arguments of the named constitutive law.
    ///
    /// @param[in] p_law Selected isotropic constitutive law.
    /// @return Number of tensor arguments of the named constitutive law.
    size_t material_parameter_count(const std::string &p_law);
}
