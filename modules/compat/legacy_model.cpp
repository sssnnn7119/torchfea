#include "legacy_model.h"

#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "numpy_archive.h"
#include "record.h"

#include <limits>

namespace torchfea::compat
{
    namespace
    {
        /// @param[in] p_solver Static solver attributes saved by the old controller.
        /// @return Validated iteration controls with defaults for missing optional fields.
        StaticOptions convert_options(const Record &p_solver)
        {
            StaticOptions options;
            if (p_solver.m_value.isNone())
            {
                return options;
            }
            TORCH_CHECK(p_solver.m_type == "StaticImplicitSolver", "Unsupported solver: ", p_solver.m_type);
            const auto limit = [&](const std::string &p_key, const int p_default)
            {
                const auto field = p_solver.get(p_key);
                const auto value = field.m_value.isNone() ? p_default : field.m_value.toInt();
                TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), "Invalid ", p_key);
                return static_cast<int>(value);
            };
            options.m_maximum_iteration = limit("maximum_iteration", options.m_maximum_iteration);
            options.m_maximum_cutbacks = limit("maximum_cutbacks", options.m_maximum_cutbacks);
            options.m_tolerance = p_solver.number("tol_error", options.m_tolerance);
            options.m_maximum_step_length = p_solver.number("_maximum_step_length", options.m_maximum_step_length);
            options.m_initial_increment = p_solver.number("initial_increment", options.m_initial_increment);
            options.m_maximum_increment = p_solver.number("maximum_increment", options.m_maximum_increment);
            options.m_minimum_increment = p_solver.number("minimum_increment", options.m_minimum_increment);
            options.m_cutback_factor = p_solver.number("cutback_factor", options.m_cutback_factor);
            options.m_growth_factor = p_solver.number("growth_factor", options.m_growth_factor);
            return options;
        }

        /// @param[in] p_source Serialized assembly containing the active model configuration.
        /// @return Mesh, placement and kinematic definitions before assigning loads.
        AssemblyDefinition convert_assembly(const Record &p_source)
        {
            TORCH_CHECK(p_source.m_type == "Assembly", "Expected a legacy Assembly.");
            AssemblyDefinition model;
            for (const auto &[name, part] : p_source.items("_parts"))
            {
                model.add_part(convert_part(part), name);
            }
            TORCH_CHECK(!model.get_parts().empty(), "Missing legacy parts.");
            for (const auto &[name, instance] : p_source.items("_instances"))
            {
                TORCH_CHECK(instance.m_type == "Instance", "Unsupported instance: ", instance.m_type);
                if (instance.enabled())
                {
                    const auto part = instance.text("part_name");
                    TORCH_CHECK(model.get_parts().contains(part), "Unknown part for ", name, ": ", part);
                    model.add_instance(
                        InstanceDefinition(part, InstanceParameters(instance.tensor("_translation", true),
                                                                    instance.tensor("_rotation", true))),
                        name);
                }
            }
            for (const auto &[name, point] : p_source.items("_reference_points"))
            {
                TORCH_CHECK(point.m_type == "ReferencePoint", "Unsupported reference point: ", point.m_type);
                model.add_reference_point(ReferencePointDefinition(ReferencePointParameters(point.tensor("node"))),
                                          name);
            }
            for (const auto &[name, constraint] : p_source.items("_constraints"))
            {
                if (constraint.enabled())
                {
                    TORCH_CHECK(constraint.m_type == "Couple", "Unsupported constraint: ", constraint.m_type);
                    model.add_constraint(CoupleDefinition(constraint.text("instance_name"),
                                                          constraint.text("set_nodes_name"),
                                                          constraint.text("rp_name")),
                                         name);
                }
            }
            for (const auto &[name, boundary] : p_source.items("_boundarys"))
            {
                if (!boundary.enabled())
                {
                    continue;
                }
                const auto components = boundary.get("indexDoF").indices();
                if (boundary.m_type == "Boundary_Condition")
                {
                    model.add_boundary(BoundaryConditionDefinition(boundary.text("instance_name"),
                                                                   boundary.text("set_nodes_name"), components),
                                       name);
                }
                else if (boundary.m_type == "Boundary_Condition_RP")
                {
                    model.add_boundary(BoundaryConditionRpDefinition(boundary.text("rp_name"), components), name);
                }
                else
                {
                    TORCH_CHECK(false, "Unsupported boundary: ", boundary.m_type);
                }
            }
            return model;
        }
    } // namespace

    std::shared_ptr<FEAController> load_legacy_model(const std::filesystem::path &p_path,
                                                     std::vector<torch::Device> p_devices)
    {
        const Record source(read_model_data(p_path));
        TORCH_CHECK(source.m_type == "FEAController", "Expected a legacy FEAController, got ", source.m_type);
        const auto assembly = source.get("assembly");
        auto definition = convert_assembly(assembly);
        auto step = convert_loads(assembly, definition);
        auto options = convert_options(source.get("solver"));
        options.m_worker_devices = std::move(p_devices);
        auto controller = std::make_shared<FEAController>(std::move(definition), options);
        controller->get_solver().add_step(std::move(step));
        return controller;
    }
} // namespace torchfea::compat
