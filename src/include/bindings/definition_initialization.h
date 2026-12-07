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
}
