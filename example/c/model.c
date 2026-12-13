#include "model.h"
#include "output.h"

torchfea_handle_tensor *scalar(double p_value)
{
    torchfea_handle_tensor *tensor;
    run(torchfea_create_Tensor(&p_value, 1, NULL, 0, &tensor));
    return tensor;
}

torchfea_handle_tensor *vector3(double p_x, double p_y, double p_z)
{
    const double values[] = {p_x, p_y, p_z};
    const int64_t shape[] = {3};
    torchfea_handle_tensor *tensor;
    run(torchfea_create_Tensor(values, 3, shape, 1, &tensor));
    return tensor;
}

void add_instance(torchfea_handle_assembly_definition *p_model, const torchfea_handle_part_definition *p_part,
                  const char *p_name, const torchfea_handle_tensor *p_translation,
                  const torchfea_handle_tensor *p_rotation)
{
    torchfea_handle_instance_definition *instance;
    run(torchfea_function_AssemblyDefinition_set_part(p_model, p_name, p_part));
    run(torchfea_create_InstanceDefinition(p_name, p_translation, p_rotation, &instance));
    run(torchfea_function_AssemblyDefinition_set_instance(p_model, p_name, instance));
    torchfea_destroy_InstanceDefinition(instance);
}

void fix_nodes(torchfea_handle_assembly_definition *p_model, const char *p_name,
               const char *p_instance, const char *p_set)
{
    const int64_t fixed[] = {0, 1, 2};
    torchfea_handle_boundary_definition *boundary;
    run(torchfea_create_BoundaryConditionDefinition(p_instance, p_set, fixed, 3, &boundary));
    run(torchfea_function_AssemblyDefinition_set_boundary(p_model, p_name, boundary));
    torchfea_destroy_BoundaryDefinition(boundary);
}

void couple_head(torchfea_handle_assembly_definition *p_model, const char *p_instance,
                 const char *p_set, double p_height)
{
    torchfea_handle_tensor *center = vector3(0., 0., p_height);
    torchfea_handle_reference_point_definition *point;
    run(torchfea_create_ReferencePointDefinition(center, &point));
    run(torchfea_function_AssemblyDefinition_set_reference_point(p_model, "RP1", point));
    torchfea_destroy_ReferencePointDefinition(point);
    torchfea_destroy_Tensor(center);

    torchfea_handle_constraint_definition *couple;
    run(torchfea_create_CoupleDefinition(p_instance, p_set, "RP1", &couple));
    run(torchfea_function_AssemblyDefinition_set_constraint(p_model, "head", couple));
    torchfea_destroy_ConstraintDefinition(couple);
}

void add_pressure(torchfea_handle_assembly_definition *p_model, torchfea_handle_work_condition *p_step,
                  const char *p_instance, const char *p_surface, double p_pressure)
{
    torchfea_handle_load_definition *load;
    run(torchfea_create_PressureDefinition(p_instance, p_surface, &load));
    run(torchfea_function_AssemblyDefinition_set_load(p_model, "pressure", load));
    torchfea_destroy_LoadDefinition(load);

    torchfea_handle_tensor *value = scalar(p_pressure);
    torchfea_handle_load_parameters *parameters;
    run(torchfea_create_PressureParameters(value, &parameters));
    run(torchfea_function_WorkCondition_set_load_parameters(p_step, "pressure", parameters));
    torchfea_destroy_LoadParameters(parameters);
    torchfea_destroy_Tensor(value);
}
