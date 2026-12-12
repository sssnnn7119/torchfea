#include "serialization/load.h"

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

namespace torchfea::archive
{
    void write_load(Writer &p_out, const LoadDefinition &p_load)
    {
        if (const auto *value = dynamic_cast<const ConcentrateForceDefinition *>(&p_load))
        {
            p_out.text("ConcentrateForce");
            p_out.text(value->m_rp_name);
            return;
        }
        if (const auto *value = dynamic_cast<const MomentDefinition *>(&p_load))
        {
            p_out.text("Moment");
            p_out.text(value->m_rp_name);
            return;
        }
        if (const auto *value = dynamic_cast<const BodyForceDefinition *>(&p_load))
        {
            p_out.text("BodyForce");
            p_out.text(value->m_instance_name);
            p_out.text(value->m_element_name);
            return;
        }
        if (const auto *value = dynamic_cast<const PenaltyDofDefinition *>(&p_load))
        {
            p_out.text("PenaltyDof");
            p_out.text(value->m_obj_name);
            p_out.integer(value->m_local_dof);
            p_out.text(value->m_obj_type);
            return;
        }
        if (const auto *value = dynamic_cast<const SpringRpRpDefinition *>(&p_load))
        {
            p_out.text("SpringRpRp");
            p_out.text(value->m_rp_name1);
            p_out.text(value->m_rp_name2);
            return;
        }
        if (const auto *value = dynamic_cast<const SpringRpPointDefinition *>(&p_load))
        {
            p_out.text("SpringRpPoint");
            p_out.text(value->m_rp_name);
            return;
        }
        if (const auto *value = dynamic_cast<const SphericalJointDefinition *>(&p_load))
        {
            p_out.text("SphericalJoint");
            p_out.text(value->m_rp_name1);
            p_out.text(value->m_rp_name2);
            return;
        }
        if (const auto *value = dynamic_cast<const SingleDoFJointDefinition *>(&p_load))
        {
            p_out.text("SingleDoFJoint");
            p_out.text(value->m_rp_name1);
            p_out.text(value->m_rp_name2);
            return;
        }
        if (const auto *value = dynamic_cast<const ContactDefinition *>(&p_load))
        {
            p_out.text("Contact");
            p_out.text(value->m_instance_name1);
            p_out.text(value->m_instance_name2);
            p_out.text(value->m_surface_name1);
            p_out.text(value->m_surface_name2);
            p_out.real(value->m_mesh_size);
            p_out.integer(value->m_pair_batch_size);
            return;
        }
        if (const auto *value = dynamic_cast<const ContactSelfDefinition *>(&p_load))
        {
            p_out.text("ContactSelf");
            p_out.text(value->m_instance_name);
            p_out.text(value->m_surface_name);
            p_out.real(value->m_ignore_min_normal);
            p_out.real(value->m_ignore_max_normal);
            p_out.real(value->m_initial_detect_ratio);
            p_out.real(value->m_mesh_size);
            p_out.integer(value->m_pair_batch_size);
            return;
        }
        if (const auto *value = dynamic_cast<const PressureDefinition *>(&p_load))
        {
            p_out.text("Pressure");
            p_out.text(value->m_instance_name);
            p_out.text(value->m_surface_name);
            return;
        }
        TORCH_CHECK(false, "Unsupported load load.");
    }

    std::shared_ptr<const LoadDefinition> read_load(Reader &p_in)
    {
        const auto type = p_in.text();
        if (type == "ConcentrateForce")
        {
            const auto rp_name = p_in.text();
            return std::make_shared<ConcentrateForceDefinition>(rp_name);
        }
        if (type == "Moment")
        {
            const auto rp_name = p_in.text();
            return std::make_shared<MomentDefinition>(rp_name);
        }
        if (type == "BodyForce")
        {
            const auto instance_name = p_in.text();
            const auto element_name = p_in.text();
            return std::make_shared<BodyForceDefinition>(instance_name, element_name);
        }
        if (type == "PenaltyDof")
        {
            const auto obj_name = p_in.text();
            const auto s = p_in.integer();
            const auto obj_type = p_in.text();
            return std::make_shared<PenaltyDofDefinition>(obj_name, s, obj_type);
        }
        if (type == "SpringRpRp")
        {
            const auto rp_name1 = p_in.text();
            const auto rp_name2 = p_in.text();
            return std::make_shared<SpringRpRpDefinition>(rp_name1, rp_name2);
        }
        if (type == "SpringRpPoint")
        {
            const auto rp_name = p_in.text();
            return std::make_shared<SpringRpPointDefinition>(rp_name);
        }
        if (type == "SphericalJoint")
        {
            const auto rp_name1 = p_in.text();
            const auto rp_name2 = p_in.text();
            return std::make_shared<SphericalJointDefinition>(rp_name1, rp_name2);
        }
        if (type == "SingleDoFJoint")
        {
            const auto rp_name1 = p_in.text();
            const auto rp_name2 = p_in.text();
            return std::make_shared<SingleDoFJointDefinition>(rp_name1, rp_name2);
        }
        if (type == "Contact")
        {
            const auto instance_name1 = p_in.text();
            const auto instance_name2 = p_in.text();
            const auto surface_name1 = p_in.text();
            const auto surface_name2 = p_in.text();
            const auto mesh_size = p_in.real();
            const auto pair_batch_size = p_in.integer();
            return std::make_shared<ContactDefinition>(instance_name1, instance_name2, surface_name1,
                                                       surface_name2, mesh_size, pair_batch_size);
        }
        if (type == "ContactSelf")
        {
            const auto instance_name = p_in.text();
            const auto surface_name = p_in.text();
            const auto ignore_min_normal = p_in.real();
            const auto ignore_max_normal = p_in.real();
            const auto initial_detect_ratio = p_in.real();
            const auto mesh_size = p_in.real();
            const auto pair_batch_size = p_in.integer();
            return std::make_shared<ContactSelfDefinition>(instance_name, surface_name, ignore_min_normal,
                                                           ignore_max_normal, initial_detect_ratio, mesh_size,
                                                           pair_batch_size);
        }
        if (type == "Pressure")
        {
            const auto instance_name = p_in.text();
            const auto surface_name = p_in.text();
            return std::make_shared<PressureDefinition>(instance_name, surface_name);
        }
        TORCH_CHECK(false, "Unknown load load: ", type);
    }

    void write_parameters(Writer &p_out, const LoadParameters &p_parameters)
    {
        if (const auto *value = dynamic_cast<const ConcentrateForceParameters *>(&p_parameters))
        {
            p_out.text("ConcentrateForce");
            p_out.tensor(value->m_force);
            return;
        }
        if (const auto *value = dynamic_cast<const MomentParameters *>(&p_parameters))
        {
            p_out.text("Moment");
            p_out.tensor(value->m_moment);
            return;
        }
        if (const auto *value = dynamic_cast<const BodyForceParameters *>(&p_parameters))
        {
            p_out.text("BodyForce");
            p_out.tensor(value->m_force_density);
            return;
        }
        if (const auto *value = dynamic_cast<const PenaltyDofParameters *>(&p_parameters))
        {
            p_out.text("PenaltyDof");
            p_out.tensor(value->m_k);
            p_out.tensor(value->m_target);
            return;
        }
        if (const auto *value = dynamic_cast<const SpringRpRpParameters *>(&p_parameters))
        {
            p_out.text("SpringRpRp");
            p_out.tensor(value->m_k);
            p_out.tensor(value->m_rest_length);
            return;
        }
        if (const auto *value = dynamic_cast<const SpringRpPointParameters *>(&p_parameters))
        {
            p_out.text("SpringRpPoint");
            p_out.tensor(value->m_k);
            p_out.tensor(value->m_point);
            p_out.tensor(value->m_rest_length);
            return;
        }
        if (const auto *value = dynamic_cast<const SphericalJointParameters *>(&p_parameters))
        {
            p_out.text("SphericalJoint");
            p_out.tensor(value->m_k);
            p_out.tensor(value->m_connection_point);
            return;
        }
        if (const auto *value = dynamic_cast<const SingleDoFJointParameters *>(&p_parameters))
        {
            p_out.text("SingleDoFJoint");
            p_out.tensor(value->m_k);
            p_out.tensor(value->m_connection_point);
            p_out.tensor(value->m_free_direction);
            return;
        }
        if (const auto *value = dynamic_cast<const ContactParameters *>(&p_parameters))
        {
            p_out.text("Contact");
            p_out.tensor(value->m_penalty_distance_f);
            p_out.tensor(value->m_penalty_factor_f);
            p_out.tensor(value->m_penalty_start_g);
            p_out.tensor(value->m_penalty_end_g);
            p_out.tensor(value->m_penalty_threshold_h);
            p_out.tensor(value->m_penalty_ratio_h);
            return;
        }
        if (const auto *value = dynamic_cast<const ContactSelfParameters *>(&p_parameters))
        {
            p_out.text("ContactSelf");
            p_out.tensor(value->m_penalty_distance_f);
            p_out.tensor(value->m_penalty_factor_f);
            p_out.tensor(value->m_penalty_start_g);
            p_out.tensor(value->m_penalty_end_g);
            p_out.tensor(value->m_penalty_threshold_h);
            p_out.tensor(value->m_penalty_ratio_h);
            return;
        }
        if (const auto *value = dynamic_cast<const PressureParameters *>(&p_parameters))
        {
            p_out.text("Pressure");
            p_out.tensor(value->m_pressure);
            return;
        }
        TORCH_CHECK(false, "Unsupported load parameters.");
    }

    std::shared_ptr<const LoadParameters> read_parameters(Reader &p_in)
    {
        const auto type = p_in.text();
        if (type == "ConcentrateForce")
        {
            const auto force = p_in.tensor();
            return std::make_shared<ConcentrateForceParameters>(force);
        }
        if (type == "Moment")
        {
            const auto moment = p_in.tensor();
            return std::make_shared<MomentParameters>(moment);
        }
        if (type == "BodyForce")
        {
            const auto force_density = p_in.tensor();
            return std::make_shared<BodyForceParameters>(force_density);
        }
        if (type == "PenaltyDof")
        {
            const auto k = p_in.tensor();
            const auto target = p_in.tensor();
            return std::make_shared<PenaltyDofParameters>(k, target);
        }
        if (type == "SpringRpRp")
        {
            const auto k = p_in.tensor();
            const auto rest_length = p_in.tensor();
            return std::make_shared<SpringRpRpParameters>(k, rest_length);
        }
        if (type == "SpringRpPoint")
        {
            const auto k = p_in.tensor();
            const auto point = p_in.tensor();
            const auto rest_length = p_in.tensor();
            return std::make_shared<SpringRpPointParameters>(k, point, rest_length);
        }
        if (type == "SphericalJoint")
        {
            const auto k = p_in.tensor();
            const auto connection_point = p_in.tensor();
            return std::make_shared<SphericalJointParameters>(k, connection_point);
        }
        if (type == "SingleDoFJoint")
        {
            const auto k = p_in.tensor();
            const auto connection_point = p_in.tensor();
            const auto free_direction = p_in.tensor();
            return std::make_shared<SingleDoFJointParameters>(k, connection_point, free_direction);
        }
        if (type == "Contact")
        {
            const auto penalty_distance_f = p_in.tensor();
            const auto penalty_factor_f = p_in.tensor();
            const auto penalty_start_g = p_in.tensor();
            const auto penalty_end_g = p_in.tensor();
            const auto penalty_threshold_h = p_in.tensor();
            const auto penalty_ratio_h = p_in.tensor();
            return std::make_shared<ContactParameters>(penalty_distance_f, penalty_factor_f, penalty_start_g,
                                                       penalty_end_g, penalty_threshold_h, penalty_ratio_h);
        }
        if (type == "ContactSelf")
        {
            const auto penalty_distance_f = p_in.tensor();
            const auto penalty_factor_f = p_in.tensor();
            const auto penalty_start_g = p_in.tensor();
            const auto penalty_end_g = p_in.tensor();
            const auto penalty_threshold_h = p_in.tensor();
            const auto penalty_ratio_h = p_in.tensor();
            return std::make_shared<ContactSelfParameters>(penalty_distance_f, penalty_factor_f, penalty_start_g,
                                                           penalty_end_g, penalty_threshold_h, penalty_ratio_h);
        }
        if (type == "Pressure")
        {
            const auto pressure = p_in.tensor();
            return std::make_shared<PressureParameters>(pressure);
        }
        TORCH_CHECK(false, "Unknown load parameters: ", type);
    }
} // namespace torchfea::archive
