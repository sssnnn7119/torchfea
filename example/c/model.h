#ifndef TORCHFEA_EXAMPLE_MODEL_H
#define TORCHFEA_EXAMPLE_MODEL_H

#include "torchfea.h"

/// Creates a scalar tensor owned by the caller.
/// @param[in] p_value Scalar value.
/// @return Tensor to release with torchfea_destroy_Tensor.
torchfea_handle_tensor *scalar(double p_value);

/// Creates a three-component vector owned by the caller.
/// @param[in] p_x X component.
/// @param[in] p_y Y component.
/// @param[in] p_z Z component.
/// @return Tensor to release with torchfea_destroy_Tensor.
torchfea_handle_tensor *vector3(double p_x, double p_y, double p_z);

/// Adds a part and an identically named instance to the assembly.
/// @param[in,out] p_model Assembly to edit.
/// @param[in] p_part Imported part definition.
/// @param[in] p_name Part and instance name.
/// @param[in] p_translation Placement vector, or NULL for zero.
/// @param[in] p_rotation Rotation vector in radians, or NULL for zero.
void add_instance(torchfea_handle_assembly_definition *p_model, const torchfea_handle_part_definition *p_part,
                  const char *p_name, const torchfea_handle_tensor *p_translation,
                  const torchfea_handle_tensor *p_rotation);

/// Fixes all three translations of a node set.
/// @param[in,out] p_model Assembly to edit.
/// @param[in] p_name Boundary name.
/// @param[in] p_instance Instance name.
/// @param[in] p_set Node set on the instance.
void fix_nodes(torchfea_handle_assembly_definition *p_model, const char *p_name,
               const char *p_instance, const char *p_set);

/// Couples the head node set to RP1 on the z axis.
/// @param[in,out] p_model Assembly to edit.
/// @param[in] p_instance Instance name.
/// @param[in] p_set Head node set.
/// @param[in] p_height Reference point z coordinate.
void couple_head(torchfea_handle_assembly_definition *p_model, const char *p_instance,
                 const char *p_set, double p_height);

/// Defines a surface pressure and sets its target in one work condition.
/// @param[in,out] p_model Assembly to edit.
/// @param[in,out] p_step Work condition receiving the pressure.
/// @param[in] p_instance Instance name.
/// @param[in] p_surface Loaded surface.
/// @param[in] p_pressure Pressure target.
void add_pressure(torchfea_handle_assembly_definition *p_model, torchfea_handle_work_condition *p_step,
                  const char *p_instance, const char *p_surface, double p_pressure);

#endif
