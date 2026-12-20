#pragma once

#include "tensor.hpp"

namespace torchfea::api
{
    /// Placement of a named force, pressure, joint, spring or contact.
    class LoadDefinition : public detail::Handle<torchfea_handle_load_definition, torchfea_destroy_LoadDefinition>
    {
    public:
        using Handle::Handle;

        /// Defines the targets and topology of Pressure.
        /// @param[in] p_instance_name Required instance name.
        /// @param[in] p_surface_name Required surface name.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition pressure(const std::string &p_instance_name,
                                                     const std::string &p_surface_name)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_PressureDefinition, p_instance_name.c_str(), p_surface_name.c_str()));
        }

        /// Defines the targets and topology of ConcentrateForce.
        /// @param[in] p_rp_name Required rp name.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition concentrate_force(const std::string &p_rp_name)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_ConcentrateForceDefinition, p_rp_name.c_str()));
        }

        /// Defines the targets and topology of Moment.
        /// @param[in] p_rp_name Required rp name.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition moment(const std::string &p_rp_name)
        {
            return LoadDefinition(
                detail::output<torchfea_handle_load_definition *>(torchfea_create_MomentDefinition, p_rp_name.c_str()));
        }

        /// Defines the targets and topology of BodyForce.
        /// @param[in] p_instance_name Required instance name.
        /// @param[in] p_element_name Required element name.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition body_force(const std::string &p_instance_name,
                                                       const std::string &p_element_name)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_BodyForceDefinition, p_instance_name.c_str(), p_element_name.c_str()));
        }

        /// Defines the targets and topology of PenaltyDof.
        /// @param[in] p_obj_name Required obj name.
        /// @param[in] p_local_dof Zero-based local full coordinate.
        /// @param[in] p_obj_type Target type instance, rp or auto. nullptr selects auto.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition penalty_dof(const std::string &p_obj_name, std::int64_t p_local_dof,
                                                        const char *p_obj_type = nullptr)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_PenaltyDofDefinition, p_obj_name.c_str(), p_local_dof, p_obj_type));
        }

        /// Defines the targets and topology of SpringRpRp.
        /// @param[in] p_rp_name1 Required rp name1.
        /// @param[in] p_rp_name2 Required rp name2.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition spring_rp_rp(const std::string &p_rp_name1, const std::string &p_rp_name2)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_SpringRpRpDefinition, p_rp_name1.c_str(), p_rp_name2.c_str()));
        }

        /// Defines the targets and topology of SpringRpPoint.
        /// @param[in] p_rp_name Required rp name.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition spring_rp_point(const std::string &p_rp_name)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_SpringRpPointDefinition, p_rp_name.c_str()));
        }

        /// Defines the targets and topology of SphericalJoint.
        /// @param[in] p_rp_name1 Required rp name1.
        /// @param[in] p_rp_name2 Required rp name2.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition spherical_joint(const std::string &p_rp_name1,
                                                            const std::string &p_rp_name2)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_SphericalJointDefinition, p_rp_name1.c_str(), p_rp_name2.c_str()));
        }

        /// Defines the targets and topology of SingleDoFJoint.
        /// @param[in] p_rp_name1 Required rp name1.
        /// @param[in] p_rp_name2 Required rp name2.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition single_dof_joint(const std::string &p_rp_name1,
                                                             const std::string &p_rp_name2)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_SingleDoFJointDefinition, p_rp_name1.c_str(), p_rp_name2.c_str()));
        }

        /// Defines the targets and topology of Contact.
        /// @param[in] p_instance_name1 Required instance name1.
        /// @param[in] p_instance_name2 Required instance name2.
        /// @param[in] p_surface_name1 Required surface name1.
        /// @param[in] p_surface_name2 Required surface name2.
        /// @param[in] p_mesh_size Search padding, normally 1.
        /// @param[in] p_pair_batch_size Maximum active pairs per batch, normally 256.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition contact(const std::string &p_instance_name1,
                                                    const std::string &p_instance_name2,
                                                    const std::string &p_surface_name1,
                                                    const std::string &p_surface_name2, double p_mesh_size,
                                                    std::int64_t p_pair_batch_size)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_ContactDefinition, p_instance_name1.c_str(), p_instance_name2.c_str(),
                p_surface_name1.c_str(), p_surface_name2.c_str(), p_mesh_size, p_pair_batch_size));
        }

        /// Defines the targets and topology of ContactSelf.
        /// @param[in] p_instance_name Required instance name.
        /// @param[in] p_surface_name Required surface name.
        /// @param[in] p_ignore_min_normal Lower normal cutoff, normally 0.5.
        /// @param[in] p_ignore_max_normal Upper normal cutoff, normally 1.5.
        /// @param[in] p_initial_detect_ratio Search distance multiplier, normally 1.5.
        /// @param[in] p_mesh_size Search padding, normally 1.
        /// @param[in] p_pair_batch_size Maximum active pairs per batch, normally 256.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] static LoadDefinition contact_self(const std::string &p_instance_name,
                                                         const std::string &p_surface_name, double p_ignore_min_normal,
                                                         double p_ignore_max_normal, double p_initial_detect_ratio,
                                                         double p_mesh_size, std::int64_t p_pair_batch_size)
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_create_ContactSelfDefinition, p_instance_name.c_str(), p_surface_name.c_str(),
                p_ignore_min_normal, p_ignore_max_normal, p_initial_detect_ratio, p_mesh_size, p_pair_batch_size));
        }

        /// Reports the concrete built-in load class for an imported or constructed definition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_type() const
        {
            return detail::text(detail::output<const char *>(torchfea_function_LoadDefinition_get_type, this->get()));
        }

        /// Reads instance name from PressureDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_pressure_instance_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_PressureDefinition_get_instance_name, this->get()));
        }

        /// Reads surface name from PressureDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_pressure_surface_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_PressureDefinition_get_surface_name, this->get()));
        }

        /// Reads rp name from ConcentrateForceDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_concentrate_force_rp_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ConcentrateForceDefinition_get_rp_name, this->get()));
        }

        /// Reads rp name from MomentDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_moment_rp_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_MomentDefinition_get_rp_name, this->get()));
        }

        /// Reads instance name from BodyForceDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_body_force_instance_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_BodyForceDefinition_get_instance_name, this->get()));
        }

        /// Reads element name from BodyForceDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_body_force_element_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_BodyForceDefinition_get_element_name, this->get()));
        }

        /// Reads obj name from PenaltyDofDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_penalty_dof_obj_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_PenaltyDofDefinition_get_obj_name, this->get()));
        }

        /// Reads local dof from PenaltyDofDefinition.
        /// @return Penalty dof local dof.
        [[nodiscard]] std::int64_t get_penalty_dof_local_dof() const
        {
            return detail::output<std::int64_t>(torchfea_function_PenaltyDofDefinition_get_local_dof, this->get());
        }

        /// Reads obj type from PenaltyDofDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_penalty_dof_obj_type() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_PenaltyDofDefinition_get_obj_type, this->get()));
        }

        /// Reads rp name1 from SpringRpRpDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_spring_rp_rp_name1() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_SpringRpRpDefinition_get_rp_name1, this->get()));
        }

        /// Reads rp name2 from SpringRpRpDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_spring_rp_rp_name2() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_SpringRpRpDefinition_get_rp_name2, this->get()));
        }

        /// Reads rp name from SpringRpPointDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_spring_rp_point_rp_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_SpringRpPointDefinition_get_rp_name, this->get()));
        }

        /// Reads rp name1 from SphericalJointDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_spherical_joint_rp_name1() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_SphericalJointDefinition_get_rp_name1, this->get()));
        }

        /// Reads rp name2 from SphericalJointDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_spherical_joint_rp_name2() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_SphericalJointDefinition_get_rp_name2, this->get()));
        }

        /// Reads rp name1 from SingleDoFJointDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_single_dof_joint_rp_name1() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_SingleDoFJointDefinition_get_rp_name1, this->get()));
        }

        /// Reads rp name2 from SingleDoFJointDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_single_dof_joint_rp_name2() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_SingleDoFJointDefinition_get_rp_name2, this->get()));
        }

        /// Reads instance name1 from ContactDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_contact_instance_name1() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ContactDefinition_get_instance_name1, this->get()));
        }

        /// Reads instance name2 from ContactDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_contact_instance_name2() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ContactDefinition_get_instance_name2, this->get()));
        }

        /// Reads surface name1 from ContactDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_contact_surface_name1() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ContactDefinition_get_surface_name1, this->get()));
        }

        /// Reads surface name2 from ContactDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_contact_surface_name2() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ContactDefinition_get_surface_name2, this->get()));
        }

        /// Reads mesh size from ContactDefinition.
        /// @return Contact mesh size.
        [[nodiscard]] double get_contact_mesh_size() const
        {
            return detail::output<double>(torchfea_function_ContactDefinition_get_mesh_size, this->get());
        }

        /// Reads pair batch size from ContactDefinition.
        /// @return Contact pair batch size.
        [[nodiscard]] std::int64_t get_contact_pair_batch_size() const
        {
            return detail::output<std::int64_t>(torchfea_function_ContactDefinition_get_pair_batch_size, this->get());
        }

        /// Reads instance name from ContactSelfDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_contact_self_instance_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ContactSelfDefinition_get_instance_name, this->get()));
        }

        /// Reads surface name from ContactSelfDefinition.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_contact_self_surface_name() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_ContactSelfDefinition_get_surface_name, this->get()));
        }

        /// Reads ignore min normal from ContactSelfDefinition.
        /// @return Contact self ignore min normal.
        [[nodiscard]] double get_contact_self_ignore_min_normal() const
        {
            return detail::output<double>(torchfea_function_ContactSelfDefinition_get_ignore_min_normal, this->get());
        }

        /// Reads ignore max normal from ContactSelfDefinition.
        /// @return Contact self ignore max normal.
        [[nodiscard]] double get_contact_self_ignore_max_normal() const
        {
            return detail::output<double>(torchfea_function_ContactSelfDefinition_get_ignore_max_normal, this->get());
        }

        /// Reads initial detect ratio from ContactSelfDefinition.
        /// @return Contact self initial detect ratio.
        [[nodiscard]] double get_contact_self_initial_detect_ratio() const
        {
            return detail::output<double>(torchfea_function_ContactSelfDefinition_get_initial_detect_ratio,
                                          this->get());
        }

        /// Reads mesh size from ContactSelfDefinition.
        /// @return Contact self mesh size.
        [[nodiscard]] double get_contact_self_mesh_size() const
        {
            return detail::output<double>(torchfea_function_ContactSelfDefinition_get_mesh_size, this->get());
        }

        /// Reads pair batch size from ContactSelfDefinition.
        /// @return Contact self pair batch size.
        [[nodiscard]] std::int64_t get_contact_self_pair_batch_size() const
        {
            return detail::output<std::int64_t>(torchfea_function_ContactSelfDefinition_get_pair_batch_size,
                                                this->get());
        }
    };

    /// Physical values assigned to a load in one work condition.
    class LoadParameters : public detail::Handle<torchfea_handle_load_parameters, torchfea_destroy_LoadParameters>
    {
    public:
        using Handle::Handle;

        /// Copies Pressure inputs into a polymorphic load record.
        /// @param[in] p_pressure Required. Scalar pressure.
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters pressure(const Tensor &p_pressure)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(torchfea_create_PressureParameters,
                                                                                    p_pressure.get()));
        }

        /// Copies ConcentrateForce inputs into a polymorphic load record.
        /// @param[in] p_force Required. Force vector [3].
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters concentrate_force(const Tensor &p_force)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_ConcentrateForceParameters, p_force.get()));
        }

        /// Copies Moment inputs into a polymorphic load record.
        /// @param[in] p_moment Required. Moment vector [3].
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters moment(const Tensor &p_moment)
        {
            return LoadParameters(
                detail::output<torchfea_handle_load_parameters *>(torchfea_create_MomentParameters, p_moment.get()));
        }

        /// Copies BodyForce inputs into a polymorphic load record.
        /// @param[in] p_force_density Required. Body force density [3].
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters body_force(const Tensor &p_force_density)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(torchfea_create_BodyForceParameters,
                                                                                    p_force_density.get()));
        }

        /// Copies PenaltyDof inputs into a polymorphic load record.
        /// @param[in] p_k Required. Scalar stiffness.
        /// @param[in] p_target Required. Prescribed scalar coordinate.
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters penalty_dof(const Tensor &p_k, const Tensor &p_target)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_PenaltyDofParameters, p_k.get(), p_target.get()));
        }

        /// Copies SpringRpRp inputs into a polymorphic load record.
        /// @param[in] p_k Required. Scalar stiffness.
        /// @param[in] p_rest_length Optional scalar. nullptr infers the initial length.
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters spring_rp_rp(const Tensor &p_k, const Tensor *p_rest_length = nullptr)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_SpringRpRpParameters, p_k.get(), p_rest_length ? p_rest_length->get() : nullptr));
        }

        /// Copies SpringRpPoint inputs into a polymorphic load record.
        /// @param[in] p_k Required. Scalar stiffness.
        /// @param[in] p_rest_length Optional scalar. nullptr infers the initial length.
        /// @param[in] p_point Required. Anchor position [3].
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters spring_rp_point(const Tensor &p_k, const Tensor *p_rest_length,
                                                            const Tensor &p_point)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_SpringRpPointParameters, p_k.get(), p_rest_length ? p_rest_length->get() : nullptr,
                p_point.get()));
        }

        /// Copies SphericalJoint inputs into a polymorphic load record.
        /// @param[in] p_k Required. Scalar stiffness.
        /// @param[in] p_connection_point Required. Joint position [3].
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters spherical_joint(const Tensor &p_k, const Tensor &p_connection_point)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_SphericalJointParameters, p_k.get(), p_connection_point.get()));
        }

        /// Copies SingleDoFJoint inputs into a polymorphic load record.
        /// @param[in] p_k Required. Scalar stiffness.
        /// @param[in] p_connection_point Required. Joint position [3].
        /// @param[in] p_free_direction Required. Translation and rotation direction [6].
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters single_dof_joint(const Tensor &p_k, const Tensor &p_connection_point,
                                                             const Tensor &p_free_direction)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_SingleDoFJointParameters, p_k.get(), p_connection_point.get(), p_free_direction.get()));
        }

        /// Copies Contact inputs into a polymorphic load record.
        /// @param[in] p_penalty_distance_f Required. Scalar penalty distance f.
        /// @param[in] p_penalty_factor_f Required. Scalar penalty factor f.
        /// @param[in] p_penalty_start_g Required. Scalar penalty start g.
        /// @param[in] p_penalty_end_g Required. Scalar penalty end g.
        /// @param[in] p_penalty_threshold_h Required. Scalar penalty threshold h.
        /// @param[in] p_penalty_ratio_h Required. Scalar penalty ratio h.
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters contact(const Tensor &p_penalty_distance_f,
                                                    const Tensor &p_penalty_factor_f, const Tensor &p_penalty_start_g,
                                                    const Tensor &p_penalty_end_g, const Tensor &p_penalty_threshold_h,
                                                    const Tensor &p_penalty_ratio_h)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_ContactParameters, p_penalty_distance_f.get(), p_penalty_factor_f.get(),
                p_penalty_start_g.get(), p_penalty_end_g.get(), p_penalty_threshold_h.get(), p_penalty_ratio_h.get()));
        }

        /// Copies ContactSelf inputs into a polymorphic load record.
        /// @param[in] p_penalty_distance_f Required. Scalar penalty distance f.
        /// @param[in] p_penalty_factor_f Required. Scalar penalty factor f.
        /// @param[in] p_penalty_start_g Required. Scalar penalty start g.
        /// @param[in] p_penalty_end_g Required. Scalar penalty end g.
        /// @param[in] p_penalty_threshold_h Required. Scalar penalty threshold h.
        /// @param[in] p_penalty_ratio_h Required. Scalar penalty ratio h.
        /// @return An owned LoadParameters handle.
        [[nodiscard]] static LoadParameters contact_self(const Tensor &p_penalty_distance_f,
                                                         const Tensor &p_penalty_factor_f,
                                                         const Tensor &p_penalty_start_g, const Tensor &p_penalty_end_g,
                                                         const Tensor &p_penalty_threshold_h,
                                                         const Tensor &p_penalty_ratio_h)
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_create_ContactSelfParameters, p_penalty_distance_f.get(), p_penalty_factor_f.get(),
                p_penalty_start_g.get(), p_penalty_end_g.get(), p_penalty_threshold_h.get(), p_penalty_ratio_h.get()));
        }

        /// Reads pressure from PressureParameters.
        /// @return Pressure tensor.
        [[nodiscard]] Tensor get_pressure() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_PressureParameters_get_pressure,
                                                                   this->get()));
        }

        /// Reads force from ConcentrateForceParameters.
        /// @return Concentrate force force tensor.
        [[nodiscard]] Tensor get_concentrate_force() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ConcentrateForceParameters_get_force, this->get()));
        }

        /// Reads moment from MomentParameters.
        /// @return Moment tensor.
        [[nodiscard]] Tensor get_moment() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_MomentParameters_get_moment, this->get()));
        }

        /// Reads force density from BodyForceParameters.
        /// @return Body force force density tensor.
        [[nodiscard]] Tensor get_body_force_density() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_BodyForceParameters_get_force_density, this->get()));
        }

        /// Reads k from PenaltyDofParameters.
        /// @return Penalty dof k tensor.
        [[nodiscard]] Tensor get_penalty_dof_k() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_PenaltyDofParameters_get_k, this->get()));
        }

        /// Reads target from PenaltyDofParameters.
        /// @return Penalty dof target tensor.
        [[nodiscard]] Tensor get_penalty_dof_target() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_PenaltyDofParameters_get_target,
                                                                   this->get()));
        }

        /// Reads k from SpringRpRpParameters.
        /// @return Spring rp rp k tensor.
        [[nodiscard]] Tensor get_spring_rp_rp_k() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_SpringRpRpParameters_get_k, this->get()));
        }

        /// Reads rest length from SpringRpRpParameters.
        /// @return Spring rp rp rest length tensor.
        [[nodiscard]] Tensor get_spring_rp_rp_rest_length() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_SpringRpRpParameters_get_rest_length, this->get()));
        }

        /// Reads k from SpringRpPointParameters.
        /// @return Spring rp point k tensor.
        [[nodiscard]] Tensor get_spring_rp_point_k() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_SpringRpPointParameters_get_k, this->get()));
        }

        /// Reads point from SpringRpPointParameters.
        /// @return Spring rp point point tensor.
        [[nodiscard]] Tensor get_spring_rp_point_coordinates() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_SpringRpPointParameters_get_point,
                                                                   this->get()));
        }

        /// Reads rest length from SpringRpPointParameters.
        /// @return Spring rp point rest length tensor.
        [[nodiscard]] Tensor get_spring_rp_point_rest_length() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_SpringRpPointParameters_get_rest_length, this->get()));
        }

        /// Reads penalty distance f from ContactBaseParameters.
        /// @return Contact base penalty distance f tensor.
        [[nodiscard]] Tensor get_contact_base_penalty_distance_f() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ContactBaseParameters_get_penalty_distance_f, this->get()));
        }

        /// Reads penalty factor f from ContactBaseParameters.
        /// @return Contact base penalty factor f tensor.
        [[nodiscard]] Tensor get_contact_base_penalty_factor_f() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ContactBaseParameters_get_penalty_factor_f, this->get()));
        }

        /// Reads penalty start g from ContactBaseParameters.
        /// @return Contact base penalty start g tensor.
        [[nodiscard]] Tensor get_contact_base_penalty_start_g() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ContactBaseParameters_get_penalty_start_g, this->get()));
        }

        /// Reads penalty end g from ContactBaseParameters.
        /// @return Contact base penalty end g tensor.
        [[nodiscard]] Tensor get_contact_base_penalty_end_g() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ContactBaseParameters_get_penalty_end_g, this->get()));
        }

        /// Reads penalty threshold h from ContactBaseParameters.
        /// @return Contact base penalty threshold h tensor.
        [[nodiscard]] Tensor get_contact_base_penalty_threshold_h() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ContactBaseParameters_get_penalty_threshold_h, this->get()));
        }

        /// Reads penalty ratio h from ContactBaseParameters.
        /// @return Contact base penalty ratio h tensor.
        [[nodiscard]] Tensor get_contact_base_penalty_ratio_h() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ContactBaseParameters_get_penalty_ratio_h, this->get()));
        }

        /// Reads k from PenaltyJointParameters.
        /// @return Penalty joint k tensor.
        [[nodiscard]] Tensor get_penalty_joint_k() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_PenaltyJointParameters_get_k, this->get()));
        }

        /// Reads connection point from PenaltyJointParameters.
        /// @return Penalty joint connection point tensor.
        [[nodiscard]] Tensor get_penalty_joint_connection_point() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_PenaltyJointParameters_get_connection_point, this->get()));
        }

        /// Reads free direction from SingleDoFJointParameters.
        /// @return Single dof joint free direction tensor.
        [[nodiscard]] Tensor get_single_dof_joint_free_direction() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_SingleDoFJointParameters_get_free_direction, this->get()));
        }

        /// Reports the load class owning this parameter record.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_type() const
        {
            return detail::text(detail::output<const char *>(torchfea_function_LoadParameters_get_type, this->get()));
        }
    };

    /// A named set of load values for one analysis step.
    class WorkCondition : public detail::Handle<torchfea_handle_work_condition, torchfea_destroy_WorkCondition>
    {
    public:
        using Handle::Handle;

        /// Creates an empty named work condition.
        /// @param[in] p_name Required nonempty registered name.
        explicit WorkCondition(const std::string &p_name)
            : Handle(detail::output<torchfea_handle_work_condition *>(torchfea_create_WorkCondition, p_name.c_str()))
        {
        }

        /// Adds or replaces the named load target, retaining a shared reference.
        /// @param[in] p_name Required nonempty registered name.
        /// @param[in] p_parameters Required load inputs. Caller retains the handle.
        void set_load_parameters(const std::string &p_name, const LoadParameters &p_parameters)
        {
            detail::check(
                torchfea_function_WorkCondition_set_load_parameters(this->get(), p_name.c_str(), p_parameters.get()));
        }

        /// Retains a named load target independently of the step.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned LoadParameters handle.
        [[nodiscard]] LoadParameters get_load_parameters(const std::string &p_name) const
        {
            return LoadParameters(detail::output<torchfea_handle_load_parameters *>(
                torchfea_function_WorkCondition_get_load_parameters, this->get(), p_name.c_str()));
        }

        /// Reads the step name.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_name() const
        {
            return detail::text(detail::output<const char *>(torchfea_function_WorkCondition_get_name, this->get()));
        }

        /// Counts target loads.
        /// @return Load count.
        [[nodiscard]] std::size_t get_load_count() const
        {
            return detail::output<std::size_t>(torchfea_function_WorkCondition_get_load_count, this->get());
        }

        /// Reads a target load name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_load_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_WorkCondition_get_load_name, this->get(), p_index));
        }
    };
}
