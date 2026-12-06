#pragma once
#include "model/assembly_definition.h"
#include "utils/tensor.h"

namespace torchfea
{
    /// Converts and stores a load, keeping the prescribed one-entry layout for pressure.
    void set_load_value(DefinitionFields &p_fields, const c10::IValue &p_value, bool p_pressure);
    /// Initializes BodyForce from its public constructor arguments.
    void initialize_body_force(DefinitionFields &p_fields, const std::string &p_instance_name,
                               const std::string &p_element_name, const c10::IValue &p_force_density);
    /// Initializes Pressure from its public constructor arguments.
    void initialize_pressure(DefinitionFields &p_fields, const std::string &p_instance_name,
                             const std::string &p_surface_set, const c10::IValue &p_pressure);
    /// Initializes Concentrate_Force from its public constructor arguments.
    void initialize_concentrate_force(DefinitionFields &p_fields, const std::string &p_rp_name,
                                      const c10::IValue &p_force);
    /// Initializes Moment from its public constructor arguments.
    void initialize_moment(DefinitionFields &p_fields, const std::string &p_rp_name,
                           const c10::IValue &p_moment);

    /// Resolves a registered load's target after the assembly assigns coordinate offsets.
    void initialize_load(const c10::intrusive_ptr<DefinitionFields> &p_load, const AssemblyDefinition &p_assembly);

    /// Integrates nodal body forces against the reference volume weights.
    Tensor body_nodal_forces(const Tensor &p_density, const Tensor &p_weights, const Tensor &p_shapes);
    /// Returns the three Cartesian indices belonging to each local node.
    Tensor cartesian_dofs(const Tensor &p_cells, int64_t p_start);
    /// Integrates body-force work on the current element positions.
    Tensor body_energy(const Tensor &p_nodes, const Tensor &p_cells, const Tensor &p_density,
                       const Tensor &p_weights, const Tensor &p_shapes);
    /// Evaluates the work of a force or moment on the corresponding reference coordinates.
    Tensor reference_work(const Tensor &p_coordinates, const Tensor &p_components, bool p_moment);
} // namespace torchfea
