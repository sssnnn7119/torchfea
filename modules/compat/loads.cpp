#include "record.h"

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

namespace torchfea::compat
{
    WorkCondition convert_loads(const Record &p_assembly, AssemblyDefinition &p_definition)
    {
        WorkCondition step{"legacy", {}};
        for (const auto &[name, load] : p_assembly.items("_loads"))
        {
            if (!load.enabled())
            {
                continue;
            }
            auto &target = step.m_load_parameters[name];
            const auto &type = load.m_type;
            if (type == "Spring_RP_Point")
            {
                p_definition.add_load(SpringRpPointDefinition(load.text("rp_name")), name);
                target = std::make_shared<SpringRpPointParameters>(load.tensor("k"), load.tensor("rest_length", true),
                                                                   load.tensor("point"));
                continue;
            }

            const auto values = load.tensor("_parameters").flatten();
            const auto check_size = [&](const int64_t p_size)
            { TORCH_CHECK(values.numel() == p_size, "Invalid parameter count for legacy ", type, ": ", name); };
            if (type == "Pressure")
            {
                check_size(1);
                p_definition.add_load(PressureDefinition(load.text("instance_name"), load.text("surface_set")), name);
                target = std::make_shared<PressureParameters>(values[0]);
            }
            else if (type == "Concentrate_Force")
            {
                check_size(3);
                p_definition.add_load(ConcentrateForceDefinition(load.text("rp_name")), name);
                target = std::make_shared<ConcentrateForceParameters>(values);
            }
            else if (type == "Moment")
            {
                check_size(3);
                p_definition.add_load(MomentDefinition(load.text("rp_name")), name);
                target = std::make_shared<MomentParameters>(values);
            }
            else if (type == "BodyForce")
            {
                check_size(3);
                p_definition.add_load(BodyForceDefinition(load.text("_instance_name"), load.text("_element_name")),
                                      name);
                target = std::make_shared<BodyForceParameters>(values);
            }
            else if (type == "Penalty_DoF")
            {
                check_size(2);
                p_definition.add_load(
                    PenaltyDofDefinition(load.text("obj_name"), load.get("s").m_value.toInt(), load.text("obj_type")),
                    name);
                target = std::make_shared<PenaltyDofParameters>(values[0], values[1]);
            }
            else if (type == "Spring_RP_RP")
            {
                check_size(2);
                p_definition.add_load(SpringRpRpDefinition(load.text("rp_name1"), load.text("rp_name2")), name);
                target = std::make_shared<SpringRpRpParameters>(values[0], values[1]);
            }
            else if (type == "SphericalJoint")
            {
                check_size(4);
                p_definition.add_load(SphericalJointDefinition(load.text("rp_name1"), load.text("rp_name2")), name);
                target = std::make_shared<SphericalJointParameters>(values[0], values.slice(0, 1, 4));
            }
            else if (type == "SingleDoFJoint")
            {
                check_size(10);
                p_definition.add_load(SingleDoFJointDefinition(load.text("rp_name1"), load.text("rp_name2")), name);
                target = std::make_shared<SingleDoFJointParameters>(values[0], values.slice(0, 1, 4),
                                                                    values.slice(0, 4, 10));
            }
            else if (type == "Contact" || type == "ContactSelf")
            {
                check_size(6);
                const auto size = load.number("mesh_size", 1.);
                const auto batch = load.get("pair_batch_size");
                const auto count = batch.m_value.isNone() ? 256 : batch.m_value.toInt();
                if (type == "Contact")
                {
                    p_definition.add_load(ContactDefinition(load.text("instance_name1"), load.text("instance_name2"),
                                                            load.text("surface_name1"), load.text("surface_name2"),
                                                            size, count),
                                          name);
                    target = std::make_shared<ContactParameters>(values[0], values[1], values[2], values[3], values[4],
                                                                 values[5]);
                }
                else
                {
                    p_definition.add_load(ContactSelfDefinition(load.text("instance_name"), load.text("surface_name"),
                                                                load.number("_ignore_min_normal", .5),
                                                                load.number("_ignore_max_normal", 1.5),
                                                                load.number("_initial_detact_ratio", 1.5), size, count),
                                          name);
                    target = std::make_shared<ContactSelfParameters>(values[0], values[1], values[2], values[3],
                                                                     values[4], values[5]);
                }
            }
            else
            {
                TORCH_CHECK(false, "Unsupported legacy load: ", type);
            }
        }
        return step;
    }
} // namespace torchfea::compat
