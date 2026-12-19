#include "common.h"

#include "assembly/loads/body_force.h"
#include "assembly/loads/concentrate_force.h"
#include "assembly/loads/contact.h"
#include "assembly/loads/contact_self.h"
#include "assembly/loads/moment.h"
#include "assembly/loads/penalty_dof.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/single_dof_joint.h"
#include "assembly/loads/spherical_joint.h"
#include "assembly/loads/spring_rp_point.h"
#include "assembly/loads/spring_rp_rp.h"

using namespace torchfea::detail;

extern "C"
{
torchfea_status torchfea_create_PressureDefinition(const char *p_instance_name, const char *p_surface_name,
                                                   torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::PressureDefinition>(name(p_instance_name), name(p_surface_name))};
                  });
}

torchfea_status torchfea_create_ConcentrateForceDefinition(const char *p_rp_name,
                                                           torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::ConcentrateForceDefinition>(name(p_rp_name))};
                  });
}

torchfea_status torchfea_create_MomentDefinition(const char *p_rp_name,
                                                 torchfea_handle_load_definition **p_out_definition)
{
    return output(
        p_out_definition, [&]
        { return new torchfea_handle_load_definition{std::make_shared<torchfea::MomentDefinition>(name(p_rp_name))}; });
}

torchfea_status torchfea_create_BodyForceDefinition(const char *p_instance_name, const char *p_element_name,
                                                    torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::BodyForceDefinition>(name(p_instance_name), name(p_element_name))};
                  });
}

torchfea_status torchfea_create_PenaltyDofDefinition(const char *p_obj_name, const int64_t p_local_dof,
                                                     const char *p_obj_type,
                                                     torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{std::make_shared<torchfea::PenaltyDofDefinition>(
                          name(p_obj_name), p_local_dof, p_obj_type ? name(p_obj_type) : "auto")};
                  });
}

torchfea_status torchfea_create_SpringRpRpDefinition(const char *p_rp_name1, const char *p_rp_name2,
                                                     torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SpringRpRpDefinition>(name(p_rp_name1), name(p_rp_name2))};
                  });
}

torchfea_status torchfea_create_SpringRpPointDefinition(const char *p_rp_name,
                                                        torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SpringRpPointDefinition>(name(p_rp_name))};
                  });
}

torchfea_status torchfea_create_SphericalJointDefinition(const char *p_rp_name1, const char *p_rp_name2,
                                                         torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SphericalJointDefinition>(name(p_rp_name1), name(p_rp_name2))};
                  });
}

torchfea_status torchfea_create_SingleDoFJointDefinition(const char *p_rp_name1, const char *p_rp_name2,
                                                         torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SingleDoFJointDefinition>(name(p_rp_name1), name(p_rp_name2))};
                  });
}

torchfea_status torchfea_create_ContactDefinition(const char *p_instance_name1, const char *p_instance_name2,
                                                  const char *p_surface_name1, const char *p_surface_name2,
                                                  const double p_mesh_size, const int64_t p_pair_batch_size,
                                                  torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{std::make_shared<torchfea::ContactDefinition>(
                          name(p_instance_name1), name(p_instance_name2), name(p_surface_name1), name(p_surface_name2),
                          p_mesh_size, p_pair_batch_size)};
                  });
}

torchfea_status torchfea_create_ContactSelfDefinition(const char *p_instance_name, const char *p_surface_name,
                                                      const double p_ignore_min_normal,
                                                      const double p_ignore_max_normal,
                                                      const double p_initial_detect_ratio, const double p_mesh_size,
                                                      const int64_t p_pair_batch_size,
                                                      torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{std::make_shared<torchfea::ContactSelfDefinition>(
                          name(p_instance_name), name(p_surface_name), p_ignore_min_normal, p_ignore_max_normal,
                          p_initial_detect_ratio, p_mesh_size, p_pair_batch_size)};
                  });
}

torchfea_status torchfea_function_LoadDefinition_get_type(const torchfea_handle_load_definition *p_definition,
                                                          const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

torchfea_status torchfea_function_PressureDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PressureDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_PressureDefinition_get_surface_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PressureDefinition>(p_definition).m_surface_name.c_str(); });
}

torchfea_status torchfea_function_ConcentrateForceDefinition_get_rp_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ConcentrateForceDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_MomentDefinition_get_rp_name(const torchfea_handle_load_definition *p_definition,
                                                               const char **p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::MomentDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_BodyForceDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::BodyForceDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_BodyForceDefinition_get_element_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::BodyForceDefinition>(p_definition).m_element_name.c_str(); });
}

torchfea_status torchfea_function_PenaltyDofDefinition_get_obj_name(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PenaltyDofDefinition>(p_definition).m_obj_name.c_str(); });
}

torchfea_status torchfea_function_PenaltyDofDefinition_get_local_dof(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::PenaltyDofDefinition>(p_definition).m_local_dof; });
}

torchfea_status torchfea_function_PenaltyDofDefinition_get_obj_type(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PenaltyDofDefinition>(p_definition).m_obj_type.c_str(); });
}

torchfea_status torchfea_function_SpringRpRpDefinition_get_rp_name1(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SpringRpRpDefinition>(p_definition).m_rp_name1.c_str(); });
}

torchfea_status torchfea_function_SpringRpRpDefinition_get_rp_name2(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SpringRpRpDefinition>(p_definition).m_rp_name2.c_str(); });
}

torchfea_status torchfea_function_SpringRpPointDefinition_get_rp_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SpringRpPointDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_SphericalJointDefinition_get_rp_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SphericalJointDefinition>(p_definition).m_rp_name1.c_str(); });
}

torchfea_status torchfea_function_SphericalJointDefinition_get_rp_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SphericalJointDefinition>(p_definition).m_rp_name2.c_str(); });
}

torchfea_status torchfea_function_SingleDoFJointDefinition_get_rp_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SingleDoFJointDefinition>(p_definition).m_rp_name1.c_str(); });
}

torchfea_status torchfea_function_SingleDoFJointDefinition_get_rp_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SingleDoFJointDefinition>(p_definition).m_rp_name2.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_instance_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_instance_name1.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_instance_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_instance_name2.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_surface_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_surface_name1.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_surface_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_surface_name2.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_mesh_size(const torchfea_handle_load_definition *p_definition,
                                                                  double *p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_mesh_size; });
}

torchfea_status torchfea_function_ContactDefinition_get_pair_batch_size(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_pair_batch_size; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_surface_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_surface_name.c_str(); });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_ignore_min_normal(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_ignore_min_normal; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_ignore_max_normal(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_ignore_max_normal; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_initial_detect_ratio(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_initial_detect_ratio; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_mesh_size(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_mesh_size; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_pair_batch_size(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_pair_batch_size; });
}

void torchfea_destroy_LoadDefinition(torchfea_handle_load_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_PressureParameters(const torchfea_handle_tensor *p_pressure,
                                                   torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::PressureParameters>(tensor(p_pressure))};
                  });
}

torchfea_status torchfea_create_ConcentrateForceParameters(const torchfea_handle_tensor *p_force,
                                                           torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::ConcentrateForceParameters>(tensor(p_force))};
                  });
}

torchfea_status torchfea_create_MomentParameters(const torchfea_handle_tensor *p_moment,
                                                 torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::MomentParameters>(tensor(p_moment))};
                  });
}

torchfea_status torchfea_create_BodyForceParameters(const torchfea_handle_tensor *p_force_density,
                                                    torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::BodyForceParameters>(tensor(p_force_density))};
                  });
}

torchfea_status torchfea_create_PenaltyDofParameters(const torchfea_handle_tensor *p_k,
                                                     const torchfea_handle_tensor *p_target,
                                                     torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::PenaltyDofParameters>(tensor(p_k), tensor(p_target))};
                  });
}

torchfea_status torchfea_create_SpringRpRpParameters(const torchfea_handle_tensor *p_k,
                                                     const torchfea_handle_tensor *p_rest_length,
                                                     torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SpringRpRpParameters>(
                          tensor(p_k), p_rest_length ? tensor(p_rest_length) : torch::Tensor{})};
                  });
}

torchfea_status torchfea_create_SpringRpPointParameters(const torchfea_handle_tensor *p_k,
                                                        const torchfea_handle_tensor *p_rest_length,
                                                        const torchfea_handle_tensor *p_point,
                                                        torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SpringRpPointParameters>(
                          tensor(p_k), p_rest_length ? tensor(p_rest_length) : torch::Tensor{}, tensor(p_point))};
                  });
}

torchfea_status torchfea_create_SphericalJointParameters(const torchfea_handle_tensor *p_k,
                                                         const torchfea_handle_tensor *p_connection_point,
                                                         torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SphericalJointParameters>(
                          tensor(p_k), tensor(p_connection_point))};
                  });
}

torchfea_status torchfea_create_SingleDoFJointParameters(const torchfea_handle_tensor *p_k,
                                                         const torchfea_handle_tensor *p_connection_point,
                                                         const torchfea_handle_tensor *p_free_direction,
                                                         torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SingleDoFJointParameters>(
                          tensor(p_k), tensor(p_connection_point), tensor(p_free_direction))};
                  });
}

torchfea_status torchfea_create_ContactParameters(const torchfea_handle_tensor *p_penalty_distance_f,
                                                  const torchfea_handle_tensor *p_penalty_factor_f,
                                                  const torchfea_handle_tensor *p_penalty_start_g,
                                                  const torchfea_handle_tensor *p_penalty_end_g,
                                                  const torchfea_handle_tensor *p_penalty_threshold_h,
                                                  const torchfea_handle_tensor *p_penalty_ratio_h,
                                                  torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::ContactParameters>(
                          tensor(p_penalty_distance_f), tensor(p_penalty_factor_f), tensor(p_penalty_start_g),
                          tensor(p_penalty_end_g), tensor(p_penalty_threshold_h), tensor(p_penalty_ratio_h))};
                  });
}

torchfea_status torchfea_create_ContactSelfParameters(const torchfea_handle_tensor *p_penalty_distance_f,
                                                      const torchfea_handle_tensor *p_penalty_factor_f,
                                                      const torchfea_handle_tensor *p_penalty_start_g,
                                                      const torchfea_handle_tensor *p_penalty_end_g,
                                                      const torchfea_handle_tensor *p_penalty_threshold_h,
                                                      const torchfea_handle_tensor *p_penalty_ratio_h,
                                                      torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::ContactSelfParameters>(
                          tensor(p_penalty_distance_f), tensor(p_penalty_factor_f), tensor(p_penalty_start_g),
                          tensor(p_penalty_end_g), tensor(p_penalty_threshold_h), tensor(p_penalty_ratio_h))};
                  });
}

torchfea_status torchfea_function_PressureParameters_get_pressure(const torchfea_handle_load_parameters *p_parameters,
                                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PressureParameters>(p_parameters).get_pressure()); });
}

torchfea_status torchfea_function_ConcentrateForceParameters_get_force(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::ConcentrateForceParameters>(p_parameters).get_force()); });
}

torchfea_status torchfea_function_MomentParameters_get_moment(const torchfea_handle_load_parameters *p_parameters,
                                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::MomentParameters>(p_parameters).get_moment()); });
}

torchfea_status torchfea_function_BodyForceParameters_get_force_density(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::BodyForceParameters>(p_parameters).get_force_density()); });
}

torchfea_status torchfea_function_PenaltyDofParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                             torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PenaltyDofParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_PenaltyDofParameters_get_target(const torchfea_handle_load_parameters *p_parameters,
                                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PenaltyDofParameters>(p_parameters).get_target()); });
}

torchfea_status torchfea_function_SpringRpRpParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                             torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::SpringRpRpParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_SpringRpRpParameters_get_rest_length(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::SpringRpRpParameters>(p_parameters);
                      const auto rest = value.get_rest_length();
                      return rest.defined() ? owned(rest) : nullptr;
                  });
}

torchfea_status torchfea_function_SpringRpPointParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::SpringRpPointParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_SpringRpPointParameters_get_point(const torchfea_handle_load_parameters *p_parameters,
                                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::SpringRpPointParameters>(p_parameters).get_point()); });
}

torchfea_status torchfea_function_SpringRpPointParameters_get_rest_length(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::SpringRpPointParameters>(p_parameters);
                      const auto rest = value.get_rest_length();
                      return rest.defined() ? owned(rest) : nullptr;
                  });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_distance_f(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_distance_f()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_factor_f(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_factor_f()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_start_g(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_start_g()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_end_g(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_end_g()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_threshold_h(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_threshold_h()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_ratio_h(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_ratio_h()); });
}

torchfea_status torchfea_function_PenaltyJointParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                               torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PenaltyJointParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_PenaltyJointParameters_get_connection_point(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::PenaltyJointParameters>(p_parameters).get_connection_point()); });
}

torchfea_status torchfea_function_SingleDoFJointParameters_get_free_direction(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::SingleDoFJointParameters>(p_parameters).get_free_direction()); });
}

torchfea_status torchfea_function_LoadParameters_get_type(const torchfea_handle_load_parameters *p_parameters,
                                                          const char **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &parameters = *required(p_parameters).m_value;
                      return parameters.get_type().data();
                  });
}

void torchfea_destroy_LoadParameters(torchfea_handle_load_parameters *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_BaseLoad_has_parameters(const torchfea_handle_load *p_load, int32_t *p_out_bound)
{
    return output(p_out_bound, [&] { return borrow<const torchfea::BaseLoad>(p_load).has_parameters() ? 1 : 0; });
}

torchfea_status torchfea_function_BaseLoad_get_parameter_values(const torchfea_handle_load *p_component,
                                                                torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::BaseLoad>(p_component).get_parameter_values()); });
}

torchfea_status torchfea_function_BaseLoad_get_potential_energy(const torchfea_handle_load *p_component,
                                                                const torchfea_handle_tensor *p_rgc,
                                                                torchfea_handle_tensor **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::BaseLoad>(p_component);
                      return owned(component.get_potential_energy(displacements(component, p_rgc)));
                  });
}

torchfea_status torchfea_function_BaseLoad_get_force(const torchfea_handle_load *p_component,
                                                     const torchfea_handle_tensor *p_rgc,
                                                     torchfea_handle_tensor **p_out_force_indices,
                                                     torchfea_handle_tensor **p_out_force_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::BaseLoad>(p_component);
                              const auto response = component.get_force(displacements(component, p_rgc));
                              return std::array{response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_BaseLoad_get_force_and_tangent(const torchfea_handle_load *p_component,
                                                                 const torchfea_handle_tensor *p_rgc,
                                                                 torchfea_handle_tensor **p_out_force_indices,
                                                                 torchfea_handle_tensor **p_out_force_values,
                                                                 torchfea_handle_tensor **p_out_indices,
                                                                 torchfea_handle_tensor **p_out_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values, p_out_indices, p_out_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::BaseLoad>(p_component);
                              const auto response = component.get_force_and_tangent(displacements(component, p_rgc));
                              return std::array{response.m_force.m_indices.clone(), response.m_force.m_values.clone(),
                                                response.m_indices.clone(), response.m_values.clone()};
                          });
}
} // extern "C"
