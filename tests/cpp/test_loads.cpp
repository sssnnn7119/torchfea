#include "assembly_fixture.h"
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
#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "controller.h"
#ifdef TORCHFEA_ENABLE_SENSITIVITY
#include "sensitivity/sensitivity_analyzer.h"
#endif
#include "inp/inp.h"
#include "inp/parse.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/materials/linear_elastic.h"
#include "serialization/archive.h"

#include <torch/csrc/autograd/autograd.h>
#include <torch/cuda.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <filesystem>
#include <iostream>

namespace
{
    using namespace torchfea;

    torch::Tensor scalar(const double p_value)
    {
        return torch::tensor(p_value, torch::kDouble);
    }

    torch::Tensor xyz(const double p_x, const double p_y, const double p_z)
    {
        return torch::tensor({p_x, p_y, p_z}, torch::kDouble);
    }

    void close(const torch::Tensor &p_actual, const torch::Tensor &p_expected, const std::string &p_name)
    {
        TORCH_CHECK(torch::allclose(p_actual, p_expected.to(p_actual), 3e-6, 2e-8), p_name, " maximum error ",
                    (p_actual - p_expected.to(p_actual)).abs().max().item<double>());
    }

    /// Checks that each load name selects both its definition reader and its parameter factory.
    void check_load_registration()
    {
        TORCH_CHECK(!LoadDefinition::register_type<PressureDefinition>());
        archive::Writer output;
        PressureDefinition("body", "face").serialize(output);
        WorkCondition{"step", {{"pressure", std::make_shared<PressureParameters>(scalar(2.))}}}.serialize(output);
        output.text("UnknownLoad");
        output.text("UnknownLoad");

        archive::Reader input(output.m_data);
        const auto definition = std::dynamic_pointer_cast<const PressureDefinition>(LoadDefinition::deserialize(input));
        TORCH_CHECK(definition && definition->m_instance_name == "body" && definition->m_surface_name == "face");
        const auto step = WorkCondition::deserialize(input);
        const auto parameters =
            std::dynamic_pointer_cast<const PressureParameters>(step.m_load_parameters.at("pressure"));
        TORCH_CHECK(parameters && parameters->get_pressure().item<double>() == 2.);
        TORCH_CHECK(!LoadDefinition::deserialize(input));
        TORCH_CHECK(!LoadParameters::deserialize(input));
        input.finish();
    }

    // Load records must own their data, including fields inherited from a family parameter type.
    void check_load_parameter_copies()
    {
        const auto magnitude = scalar(2.).requires_grad_(true);
        const PressureParameters source(magnitude);
        auto copy = source;
        PressureParameters assigned;
        {
            const torch::NoGradGuard guard;
            assigned = source;
            copy.set_pressure(scalar(0.));
        }
        close(source.get_pressure(), scalar(2.), "pressure copy");
        close(assigned.get_pressure(), scalar(2.), "pressure assignment");
        const auto derivative = torch::autograd::grad({assigned.get_pressure()}, {magnitude}).front();
        close(derivative, scalar(1.), "pressure assignment graph");
        TORCH_CHECK(assigned.m_values.data_ptr() != source.m_values.data_ptr());
        const auto replacement = scalar(4.).requires_grad_(true);
        copy.set_pressure(replacement);
        copy.get_pressure().zero_();
        TORCH_CHECK(copy.m_values.dim() == 1 && copy.m_values.numel() == 1);
        close(copy.m_values[0], replacement, "pressure setter");
        close(torch::autograd::grad({copy.get_pressure()}, {replacement}).front(), scalar(1.), "pressure setter graph");

        copy.set_pressure(scalar(1.));
        TORCH_CHECK(!copy.m_values.requires_grad());

        const ContactParameters contact;
        auto other = contact;
        other.set_penalty_factor_f(scalar(0.));
        TORCH_CHECK(contact.get_penalty_factor_f().item<double>() > 0.);
        const SpringRpRpParameters spring(scalar(3.));
        auto spring_copy = spring;
        spring_copy.set_k(scalar(0.));
        TORCH_CHECK(!spring_copy.get_rest_length().defined() && spring.get_k().item<double>() == 3.);
        spring_copy.set_rest_length(scalar(2.));
        close(spring_copy.m_values, torch::tensor({0., 2.}, torch::kDouble), "explicit spring length");
        spring_copy.set_rest_length({});
        TORCH_CHECK(spring_copy.m_values.numel() == 1 && !spring_copy.get_rest_length().defined());

        SpringRpPointParameters anchored(scalar(3.), scalar(4.), xyz(1., 2., 3.));
        anchored.set_point(xyz(5., 6., 7.));
        close(anchored.m_values, torch::tensor({3., 4., 5., 6., 7.}, torch::kDouble), "spring field order");
        close(anchored.get_point(), xyz(5., 6., 7.), "spring point");
        anchored.set_rest_length({});
        close(anchored.m_values, torch::tensor({3., 5., 6., 7.}, torch::kDouble), "inferred spring length");
        TORCH_CHECK(!anchored.get_rest_length().defined());
        anchored.set_point(xyz(8., 9., 10.));
        auto length = scalar(2.).requires_grad_(true);
        anchored.set_rest_length(length);
        close(anchored.m_values, torch::tensor({3., 2., 8., 9., 10.}, torch::kDouble), "restored spring length");
        close(torch::autograd::grad({anchored.m_values[1]}, {length}).front(), scalar(1.), "spring length graph");
        close(anchored.get_point(), xyz(8., 9., 10.), "restored spring point");
    }

    // Check a component separately so errors cannot cancel between load families.
    void check_load(Assembly &p_assembly, const std::string &p_name, const torch::Tensor &p_rgc)
    {
        auto &load = p_assembly.get_load(p_name);
        const auto scatter = [&](const ForceContribution &p_force)
        { return torch::zeros_like(p_rgc).index_add_(0, p_force.m_indices, p_force.m_values); };
        const auto before = load.get_parameter_values();
        auto query = load.get_parameter_values();
        TORCH_CHECK(query.dim() == 1 && query.device() == p_rgc.device() && query.dtype() == torch::kDouble);
        query.zero_();
        auto leaf = p_assembly.enable_load_gradients({p_name}).front();
        TORCH_CHECK(leaf.device() == p_rgc.device() && load.get_parameter_values().device() == p_rgc.device(),
                    p_name, " gradient parameters must stay on the assembly device");
        close(leaf, before, p_name + " isolated parameter query");
        TORCH_CHECK(leaf.is_leaf() && leaf.requires_grad());
        close(torch::autograd::grad({load.get_parameter_values().sum()}, {leaf}).front(), torch::ones_like(leaf),
              p_name + " parameter query graph");
        const auto displacement = p_rgc.clone().requires_grad_(true);
        const auto response = load.get_force_and_tangent(displacement);
        const auto force = scatter(response.m_force);
        TORCH_CHECK(force.abs().max().item<double>() > 0., p_name, " unexpectedly inactive");
        close(force, scatter(load.get_force(displacement)), p_name + " force");
        const auto energy = load.get_potential_energy(displacement);
        // Python 1bd4599, joint.py and contact.py, two four-node tetrahedra per instance.
        // Compare potential, force norm and the Frobenius norm of the consistent tangent.
        if (p_rgc.numel() == 60)
        {
            static const std::map<std::string, std::array<double, 3>> reference{
                {"ball", {-5.462807542933257e-05, .023340573785923042, 8.168842614881752}},
                {"hinge", {-5.8165880298150295e-05, .023581268128923884, 9.952810474676683}},
                {"contact", {-.004160189894560912, .006794904553070626, .01760340109766143}},
                {"self", {-.0040936423063226346, .0066845046892500485, .017387188773991258}}};
            if (const auto it = reference.find(p_name); it != reference.end())
            {
                const auto &expected = it->second;
                const auto actual = torch::stack({energy, force.norm(), response.m_values.norm()});
                TORCH_CHECK(torch::allclose(actual.cpu(), xyz(expected[0], expected[1], expected[2]), 1e-10, 1e-12),
                            "Python reference mismatch for ", p_name, ": ", actual);
            }
        }
        const auto derivative = torch::autograd::grad({energy}, {displacement}).front();
        close(force, derivative, p_name + " energy gradient");

        const auto direction = torch::arange(p_rgc.numel(), p_rgc.options()).cos();
        const auto tangent = torch::zeros_like(p_rgc).index_add_(
            0, response.m_indices[0], response.m_values * direction.index_select(0, response.m_indices[1]));
        const auto gradient = torch::autograd::grad({force.dot(direction)}, {leaf}, {}, true, true).front();
        TORCH_CHECK(gradient.isfinite().all().item<bool>() && gradient.norm().item<double>() > 0., p_name,
                    " parameter gradient");
        if (p_name == "contact" || p_name == "self")
        {
            const auto mixed = torch::autograd::grad({gradient[0]}, {displacement}).front();
            TORCH_CHECK(mixed.isfinite().all().item<bool>() && mixed.norm().item<double>() > 0.);
        }

        const torch::NoGradGuard guard;
        constexpr double h = 1e-6;
        const auto plus = scatter(load.get_force(p_rgc + h * direction));
        const auto minus = scatter(load.get_force(p_rgc - h * direction));
        close(tangent, (plus - minus) / (2 * h), p_name + " tangent");
    }

    void check_inp(AssemblyDefinition p_definition, WorkCondition p_step, const std::filesystem::path &p_dir)
    {
        const auto export_job = [](const FEAController &p_model)
        { return inp::FeaInp::from_controller(p_model, true, .1, 1e-6, .1, 1000, true); };
        const auto rejects = [](const auto &p_action, const std::string &p_reason)
        {
            try
            {
                p_action();
            }
            catch (const std::exception &error)
            {
                TORCH_CHECK(std::string(error.what()).find(p_reason) != std::string::npos, error.what());
                return;
            }
            TORCH_CHECK(false, "Expected rejection: ", p_reason);
        };
        p_definition.set_load(std::make_shared<SingleDoFJointDefinition>("r", "s"), "slide");
        p_step.m_load_parameters["slide"] = std::make_shared<SingleDoFJointParameters>(
            scalar(2.), xyz(0., 0., 0.), torch::tensor({3., 4., 0., 0., 0., 0.}, torch::kDouble));
        p_definition.set_load(std::make_shared<PenaltyDofDefinition>("r", 4, "rp"), "spin");
        p_step.m_load_parameters["spin"] = std::make_shared<PenaltyDofParameters>(scalar(3.), scalar(.5));
        FEAController model(p_definition);
        auto &solver = model.get_solver();
        solver.add_step(p_step);
        rejects([&] { inp::FeaInp::from_controller(model); }, "p_native_interactions");
        auto next = p_step;
        next.m_name = "next";
        next.m_load_parameters["penalty"] = std::make_shared<PenaltyDofParameters>(scalar(4.), scalar(.125));
        solver.add_step(next, p_step.m_name);
        const auto path = p_dir / "loads.inp";
        const auto job = export_job(model);
        job.to_inp(path);
        const auto restored = inp::FeaInp::from_inp(path).to_controller();
        const auto &loads = restored->get_definition().get_loads();
        TORCH_CHECK(loads.size() == p_definition.get_loads().size());
        TORCH_CHECK(restored->get_definition().get_reference_points().size() == 2);
        TORCH_CHECK(job.to_controller()->get_definition().get_loads().size() == loads.size());
        TORCH_CHECK(dynamic_cast<const ConcentrateForceDefinition &>(*loads.at("force:r")).m_rp_name == "r");
        TORCH_CHECK(dynamic_cast<const MomentDefinition &>(*loads.at("moment:s")).m_rp_name == "s");
        TORCH_CHECK(dynamic_cast<const BodyForceDefinition &>(*loads.at("body:b:C3D4")).m_instance_name == "b");
        TORCH_CHECK(dynamic_cast<const ContactDefinition &>(*loads.at("contact:a.top:b.bottom")).m_instance_name2 ==
                    "b");
        TORCH_CHECK(dynamic_cast<const ContactSelfDefinition &>(*loads.at("contact:a.both:a.both")).m_surface_name ==
                    "both");
        int spherical = 0, single = 0, ground = 0, pair = 0, penalties = 0;
        for (const auto &[name, load] : loads)
        {
            spherical += dynamic_cast<const SphericalJointDefinition *>(load.get()) != nullptr;
            single += dynamic_cast<const SingleDoFJointDefinition *>(load.get()) != nullptr;
            ground += dynamic_cast<const SpringRpPointDefinition *>(load.get()) != nullptr;
            pair += dynamic_cast<const SpringRpRpDefinition *>(load.get()) != nullptr;
            if (const auto *penalty = dynamic_cast<const PenaltyDofDefinition *>(load.get()))
            {
                ++penalties;
                TORCH_CHECK(penalty->m_local_dof == 4 && (penalty->m_obj_name == "r" || penalty->m_obj_name == "b"));
            }
        }
        TORCH_CHECK(spherical == 1 && single == 2 && ground == 1 && pair == 1 && penalties == 2);
        restored->initialize();

        const auto bytes = [](const std::filesystem::path &p_file)
        {
            std::ifstream file(p_file, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        };
        const auto text = bytes(path);
        const auto copy = p_dir / "rewritten.inp";
        inp::FeaInp::from_inp(path).to_inp(copy);
        TORCH_CHECK(text == bytes(copy));
        const auto records = inp::text::parse(text);
        const auto &assembly = records.select<inp::Assembly>().front()->m_content;
        TORCH_CHECK(assembly.select<inp::Spring>().size() == 4);
        TORCH_CHECK(assembly.select<inp::MultiPointConstraint>().size() == 5);
        TORCH_CHECK(assembly.select<inp::ConnectorSection>().size() == 3);
        const auto qualified = inp::text::parse("*Element, type=SPRING1, elset=penalties\n1, b.2\n2, b.3\n");
        const auto blocks = qualified.select<inp::Elements>();
        TORCH_CHECK(blocks.size() == 1 && blocks.front()->m_node_instance == "b");
        TORCH_CHECK(blocks.front()->m_connectivity[1][0].item<int64_t>() == 3);
        const auto axes = assembly.select<inp::Orientation>();
        TORCH_CHECK(axes.size() == 2);
        TORCH_CHECK(std::abs(axes.back()->m_first_axis[0] - .6) < 1e-12);
        TORCH_CHECK(std::abs(axes.back()->m_first_axis[1] - .8) < 1e-12);
        TORCH_CHECK(std::abs(axes.back()->m_second_axis[2] - 1.) < 1e-12);
        TORCH_CHECK(records.select<inp::ContactInclusions>().front()->m_pairs.size() == 2);
        TORCH_CHECK(records.select<inp::ContactPropertyAssignment>().front()->m_assignments.size() == 2);
        TORCH_CHECK(text.find("JOIN\n") != std::string::npos && text.find("HINGE\n") != std::string::npos &&
                    text.find("TRANSLATOR\n") != std::string::npos);
        const auto steps = records.select<inp::Step>();
        TORCH_CHECK(steps.size() == 2);
        for (size_t i = 0; i < steps.size(); ++i)
        {
            const auto &rows = steps[i]->m_content.select<inp::ConcentratedLoad>().front()->m_values;
            const auto target = std::find_if(rows.begin(), rows.end(), [](const auto &p_row)
                                             { return p_row.m_target == "b.2" && p_row.m_dof == 2; });
            TORCH_CHECK(target != rows.end() && target->m_magnitude == (i ? .5 : .12));
        }
        next.m_name = "change";
        next.m_load_parameters["spring"] = std::make_shared<SpringRpRpParameters>(scalar(6.));
        solver.add_step(next, "next");
        rejects([&] { export_job(model); }, "step-independent stiffness");

        const auto invalid_target = [&](const std::string &p_name, std::shared_ptr<const LoadParameters> p_values)
        {
            FEAController invalid(p_definition);
            auto target = p_step;
            target.m_load_parameters[p_name] = std::move(p_values);
            invalid.get_solver().add_step(target);
            export_job(invalid);
        };
        rejects([&] { invalid_target("spring", std::make_shared<SpringRpRpParameters>(scalar(3.), scalar(.8))); },
                "stress-free");
        rejects(
            [&]
            {
                invalid_target("slide", std::make_shared<SingleDoFJointParameters>(scalar(2.), xyz(0., 0., 0.),
                                                                                   torch::ones({6}, torch::kDouble)));
            },
            "pure translation");
        rejects([&] { invalid_target("penalty", std::make_shared<PenaltyDofParameters>(scalar(-2.), scalar(.3))); },
                "positive");
        for (const auto &name : {"slide", "ball", "hinge"})
        {
            p_definition.delete_load(name);
            p_step.m_load_parameters.erase(name);
        }
        auto coupled = p_definition;
        coupled.set_constraint(std::make_shared<CoupleDefinition>("b", "base", "r"), "rigid");
        FEAController conflict(std::move(coupled));
        conflict.get_solver().add_step(p_step);
        rejects([&] { export_job(conflict); }, "coupled node penalty");
        FEAController ordinary(std::move(p_definition));
        ordinary.get_solver().add_step(std::move(p_step));
        const auto standard = inp::FeaInp::from_controller(ordinary);
        TORCH_CHECK(standard.to_controller()->get_definition().get_loads().contains("contact:a.top:b.bottom"));
    }

#ifdef TORCHFEA_ENABLE_SENSITIVITY
    // Differentiate a contact-load Jacobian with respect to the initial separation.
    void check_contact_design(AssemblyDefinition p_definition, const WorkCondition &p_step)
    {
        const auto loads = p_definition.get_loads();
        for (const auto &[name, load] : loads)
        {
            if (name != "contact")
            {
                p_definition.delete_load(name);
            }
        }
        auto mesh = std::make_shared<PartDefinition>(*p_definition.get_parts().at("mesh"));
        mesh->set_node_set({0, 1, 2, 3, 4, 5, 6, 7}, "all");
        mesh->set_node_set({0, 1, 3, 4, 5, 6, 7}, "support");
        mesh->set_node_set({2}, "free");
        p_definition.set_part(mesh, "mesh");
        const auto boundaries = p_definition.get_boundaries();
        for (const auto &[name, boundary] : boundaries)
        {
            p_definition.delete_boundary(name);
        }
        p_definition.set_boundary(std::make_shared<BoundaryConditionDefinition>("b", "all"), "fixed");
        p_definition.set_boundary(std::make_shared<BoundaryConditionDefinition>("a", "support"), "support");
        p_definition.set_boundary(
            std::make_shared<BoundaryConditionDefinition>("a", "free", std::vector<int64_t>{0, 1}), "guide");
        StaticOptions options;
        options.m_tolerance = 1e-11;
        FEAController model(std::move(p_definition), options);
        model.get_solver().add_step({"step", {{"contact", p_step.m_load_parameters.at("contact")}}});
        /// @param[in,out] p_model Definition receiving the placement of instance b.
        /// @param[in] p_gap Vertical contact gap.
        const auto place = [](AssemblyDefinition &p_model, const torch::Tensor &p_gap)
        {
            const auto shift = torch::stack({scalar(.02), scalar(0.), p_gap});
            p_model.set_instance(std::make_shared<InstanceDefinition>("mesh", InstanceParameters(shift)), "b");
        };
        /// @param[in] p_gap Contact gap of the solved model.
        /// @return Independent analyzer for the solved contact state.
        const auto solve = [&](const double p_gap)
        {
            place(model.get_definition(), scalar(p_gap));
            model.initialize();
            const auto results = model.solve();
            TORCH_CHECK(results.front().m_converged && results.front().m_gc.numel() == 1);
            return StaticSensitivityAnalyzer(model.get_definition(), results);
        };
        constexpr double h = 1e-5;
        const auto plus = solve(.01 + h).get_jacobian({"step"}).at("step").at("contact")[0][0];
        const auto minus = solve(.01 - h).get_jacobian({"step"}).at("step").at("contact")[0][0];
        const auto gradient =
            solve(.01).get_jacobian_sensitivity({"step"}, {"contact"}, scalar(.01), place, [](const auto &p_states)
                                                { return p_states.at("step").m_jacobian.at("contact")[0][0]; });
        TORCH_CHECK(gradient.abs().item<double>() > 1e-6);
        close(gradient, (plus - minus) / (2 * h), "contact Jacobian sensitivity");
    }
#endif

    void check_components(const std::filesystem::path &p_dir, const torch::Device p_device, const uint8_t p_order)
    {
        // Facing triangles on two disjoint tetrahedra, gap 0.1.
        const auto nodes = torch::tensor({{0., 0., .1},
                                          {1., 0., .1},
                                          {0., 1., .1},
                                          {0., 0., 1.1},
                                          {0., 0., 0.},
                                          {0., 1., 0.},
                                          {1., 0., 0.},
                                          {0., 0., -1.}},
                                         torch::kDouble);
        auto part = std::make_shared<PartDefinition>(PartParameters(nodes), p_order);
        const auto material =
            std::make_shared<LinearElasticDefinition>(LinearElasticParameters(scalar(10.), scalar(.3)));
        part->set_element(
            std::make_shared<C3D4Definition>(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}, {4, 5, 6, 7}}, material),
            "tet");
        part->add_surface(SurfaceDefinition({{"tet", {0}, 0}}), "top");
        part->add_surface(SurfaceDefinition({{"tet", {1}, 0}}), "bottom");
        part->add_surface(SurfaceDefinition({{"tet", {0, 1}, 0}}), "both");
        part->set_node_set({0, 1, 2}, "base");
        AssemblyDefinition definition;
        definition.set_part(part, "mesh");
        definition.set_instance(std::make_shared<InstanceDefinition>("mesh"), "a");
        definition.set_instance(std::make_shared<InstanceDefinition>("mesh", InstanceParameters(xyz(.02, 0., .01))),
                                "b");
        definition.set_reference_point(
            std::make_shared<ReferencePointDefinition>(ReferencePointParameters(xyz(0., 0., 0.))), "r");
        definition.set_reference_point(
            std::make_shared<ReferencePointDefinition>(ReferencePointParameters(xyz(1., 0., 0.))), "s");
        definition.set_boundary(std::make_shared<BoundaryConditionDefinition>("a", "base"), "fixed");
        definition.set_load(std::make_shared<ConcentrateForceDefinition>("r"), "force");
        definition.set_load(std::make_shared<MomentDefinition>("s"), "moment");
        definition.set_load(std::make_shared<BodyForceDefinition>("b", "tet"), "body");
        definition.set_load(std::make_shared<PenaltyDofDefinition>("b", 4, "instance"), "penalty");
        definition.set_load(std::make_shared<SpringRpRpDefinition>("r", "s"), "spring");
        definition.set_load(std::make_shared<SpringRpPointDefinition>("s"), "ground");
        definition.set_load(std::make_shared<SphericalJointDefinition>("r", "s"), "ball");
        definition.set_load(std::make_shared<SingleDoFJointDefinition>("r", "s"), "hinge");
        definition.set_load(std::make_shared<ContactDefinition>("a", "b", "top", "bottom", 1., 1), "contact");
        definition.set_load(std::make_shared<ContactSelfDefinition>("a", "both"), "self");

        WorkCondition step{"load", {}};
        auto &values = step.m_load_parameters;
        const auto v = xyz(1., 2., 3.);
        values["force"] = std::make_shared<ConcentrateForceParameters>(v);
        values["moment"] = std::make_shared<MomentParameters>(v);
        values["body"] = std::make_shared<BodyForceParameters>(v);
        values["penalty"] = std::make_shared<PenaltyDofParameters>(scalar(4.), scalar(.03));
        values["spring"] = std::make_shared<SpringRpRpParameters>(scalar(3.));
        values["ground"] = std::make_shared<SpringRpPointParameters>(scalar(3.), torch::Tensor{}, xyz(2., 0., 0.));
        values["ball"] = std::make_shared<SphericalJointParameters>(scalar(2.), xyz(.5, .1, 0.));
        values["hinge"] = std::make_shared<SingleDoFJointParameters>(
            scalar(2.), xyz(.5, .1, 0.), torch::tensor({0., 0., 0., 0., 0., 1.}, torch::kDouble));
        values["contact"] = std::make_shared<ContactParameters>(scalar(.02), scalar(2.));
        values["self"] = std::make_shared<ContactSelfParameters>(scalar(.02), scalar(2.));

        if (p_device.is_cpu() && p_order == 1)
        {
            check_inp(definition, step, p_dir);
#ifdef TORCHFEA_ENABLE_SENSITIVITY
            check_contact_design(definition, step);
#endif
        }
        FEAController source(definition);
        source.get_solver().add_step(step);
        source.save_model(p_dir / "loads.tfea");
        archive::Writer condition;
        step.serialize(condition);
        archive::Reader reader(condition.m_data);
        const auto restored = WorkCondition::deserialize(reader);
        reader.finish();
        const auto loaded = FEAController::load_model(p_dir / "loads.tfea", {p_device});
        TORCH_CHECK(loaded && restored.m_name == step.m_name);
        const auto &targets = loaded->get_solver().get_step(step.m_name).m_load_parameters;
        for (const auto &[name, parameters] : values)
        {
            const auto &target = targets.at(name);
            const auto &result = restored.m_load_parameters.at(name);
            TORCH_CHECK(loaded->get_definition().get_loads().at(name)->get_type() == parameters->get_type());
            TORCH_CHECK(target->get_type() == parameters->get_type() && result->get_type() == parameters->get_type());
            TORCH_CHECK(torch::equal(target->m_values, parameters->m_values));
            TORCH_CHECK(torch::equal(result->m_values, parameters->m_values));
        }
        if (p_device.is_cpu())
        {
            auto &assembly = loaded->initialize();
            assembly.prepare();
            const auto device = assembly.shallow_copy(torch::kMeta);
            // A meta tensor cannot be copied back to CPU, even on CPU-only CI.
            device->apply(nullptr, restored, 1.);
            for (const auto &[name, parameters] : values)
            {
                const auto &load = device->get_load(name);
                TORCH_CHECK(load.get_device().is_meta());
                const auto leaf = device->enable_load_gradients({name}).front();
                TORCH_CHECK(leaf.is_meta() && load.get_parameter_values().is_meta(), name);
            }
        }
        auto &assembly = loaded->initialize();
        assembly.prepare();
        const auto device = assembly.shallow_copy(p_device);
        TORCH_CHECK(assembly.get_device().is_cpu());
        auto &local_model = *device;
        // Exercise self-contact alone so solid activation cannot hide a missing surface mask.
        std::vector<uint8_t> active(assembly.get_num_rgc_dofs());
        assembly.get_load("self").set_required_DoFs(active);
        TORCH_CHECK(std::count(active.begin(), active.end(), 1) == (p_order == 1 ? 18 : 36));
        TORCH_CHECK(std::count(active.begin(), active.begin() + 9, 1) == 9);
        TORCH_CHECK(std::count(active.begin() + 9, active.begin() + 12, 1) == 0);
        TORCH_CHECK(std::count(active.begin() + assembly.get_rgc_slice("b").first, active.end(), 1) == 0);
        const auto zero = local_model.gc_to_rgc(local_model.get_initial_gc());
        TORCH_CHECK(p_order != 1 || zero.numel() == 60);
        const auto rgc = .008 * torch::arange(zero.numel(), zero.options()).sin();
        local_model.apply(nullptr, loaded->get_solver().get_step("load"), .5);
        close(local_model.get_load("force").get_force(zero).m_values, .5 * v, "root continuation");
        close(local_model.get_load("penalty").get_force(zero).m_values, scalar(.06), "penalty continuation");
        close(local_model.get_load("spring").get_force(zero).m_values, torch::zeros({6}), "inferred reference length");
        close(local_model.get_load("ground").get_force(zero).m_values, torch::zeros({3}),
              "inferred fixed spring length");
        local_model.apply(nullptr, restored, 1.);
        if (p_order == 1)
        {
            // One unordered pair, opposite normals, unit area factors and 0.5 quadrature weights.
            close(local_model.get_load("self").get_potential_energy(zero), -.005 * scalar(-.2).exp(), "self penalty");
        }
        for (const auto &name : {"contact", "self"})
        {
            auto &contact = local_model.get_load(name);
            const auto before = contact.get_parameter_values();
            bool rejected = false;
            try
            {
                auto condition = restored;
                auto invalid = std::make_shared<ContactParameters>();
                if (std::string(name) == "contact")
                {
                    invalid->set_penalty_threshold_h(scalar(0.));
                }
                condition.m_load_parameters.at(name) = invalid;
                local_model.apply(nullptr, condition, 1.);
            }
            catch (const c10::Error &)
            {
                rejected = true;
            }
            TORCH_CHECK(rejected && torch::equal(before, contact.get_parameter_values()));
        }
        // A wrong parameter type must fail during interpolation, before any load is updated.
        auto invalid_step = restored;
        invalid_step.m_load_parameters.at("force") = std::make_shared<MomentParameters>(v);
        const auto force_before = local_model.get_load("force").get_parameter_values();
        bool wrong_type = false;
        try
        {
            local_model.apply(nullptr, invalid_step, .5);
        }
        catch (const c10::Error &)
        {
            wrong_type = true;
        }
        TORCH_CHECK(wrong_type && torch::equal(force_before, local_model.get_load("force").get_parameter_values()));
        const auto body = local_model.get_load("body").get_force(zero);
        TORCH_CHECK(body.m_indices.min().item<int64_t>() == local_model.get_rgc_slice("b").first);
        close(body.m_values.reshape({-1, 3}).sum(0), v / 3., "integrated volume");
        const auto system = local_model.assemble_gc_system(local_model.get_initial_gc());
        TORCH_CHECK(system.m_values.isfinite().all().item<bool>());
        for (const auto &[name, value] : values)
        {
            check_load(local_model, name, rgc);
        }
        const auto snapshot = local_model.get_work_condition();
        for (const auto &[name, parameters] : snapshot.m_load_parameters)
        {
            TORCH_CHECK(parameters->m_values.is_cpu() && !parameters->m_values.requires_grad(),
                        name, " result parameters must be detached CPU snapshots");
            close(parameters->m_values, local_model.get_load(name).get_parameter_values(), name + " snapshot");
        }
        auto separated = zero.clone();
        const auto [offset, end] = local_model.get_rgc_slice("b");
        // Coincident Gauss points lie on the constant part of the distance cutoff.
        separated.slice(0, offset, end).reshape({-1, 3}).copy_(xyz(-.02, 0., .09).to(zero));
        const auto touching = local_model.get_load("contact").get_force_and_tangent(separated);
        TORCH_CHECK(touching.m_values.isfinite().all().item<bool>() &&
                    touching.m_force.m_values.isfinite().all().item<bool>());
        separated.slice(0, offset, end).fill_(10.);
        TORCH_CHECK(local_model.get_load("contact").get_force(separated).m_values.numel() == 0);
    }

    void check_solve()
    {
        AssemblyDefinition definition;
        definition.set_reference_point(
            std::make_shared<ReferencePointDefinition>(ReferencePointParameters(xyz(0., 0., 0.))), "r");
        definition.set_reference_point(
            std::make_shared<ReferencePointDefinition>(ReferencePointParameters(xyz(1., 0., 0.))), "s");
        definition.set_boundary(std::make_shared<BoundaryConditionRpDefinition>("r"), "anchor");
        definition.set_boundary(std::make_shared<BoundaryConditionRpDefinition>("s", std::vector<int64_t>{1, 2}),
                                "guide");
        definition.set_load(std::make_shared<SpringRpRpDefinition>("r", "s"), "spring");
        definition.set_load(std::make_shared<ConcentrateForceDefinition>("s"), "force");
        FEAController controller(definition);
        WorkCondition root{"root",
                           {{"spring", std::make_shared<SpringRpRpParameters>(scalar(5.), scalar(1.))},
                            {"force", std::make_shared<ConcentrateForceParameters>(xyz(.5, 0., 0.))}}};
        controller.get_solver().add_step(root);
        root.m_name = "next";
        root.m_load_parameters["force"] = std::make_shared<ConcentrateForceParameters>(xyz(1., 0., 0.));
        controller.get_solver().add_step(root, "root");
        const auto rp_job = inp::FeaInp::from_controller(controller);
        const auto restored = rp_job.to_controller();
        TORCH_CHECK(restored->get_definition().get_parts().empty());
        TORCH_CHECK(restored->get_definition().get_reference_points().size() == 2);
        TORCH_CHECK(restored->get_definition().get_loads().size() == 2);
        for (const auto &name : controller.get_solver().get_step_names())
        {
            WorkCondition step{name, {}};
            for (const auto &[key, definition] : restored->get_definition().get_loads())
            {
                const auto source = dynamic_cast<const SpringRpRpDefinition *>(definition.get()) ? "spring" : "force";
                step.m_load_parameters[key] = controller.get_solver().get_step(name).m_load_parameters.at(source);
            }
            restored->get_solver().add_step(std::move(step), controller.get_solver().get_parent(name));
        }
        const auto repeated = restored->solve();
        const auto results = controller.solve();
        TORCH_CHECK(repeated[0].m_converged && repeated[1].m_converged);
        close(repeated[0].m_gc, results[0].m_gc, "INP root spring state");
        close(repeated[1].m_gc, results[1].m_gc, "INP second spring state");
        TORCH_CHECK(results[0].m_converged && results[1].m_converged);
        close(results[0].m_gc, scalar(.1), "first displacement");
        close(results[1].m_gc, scalar(.2), "second displacement");
#ifdef TORCHFEA_ENABLE_SENSITIVITY
        const StaticSensitivityAnalyzer analyzer(controller.get_definition(), results);
        const auto jacobian = analyzer.get_jacobian({"next"}).at("next");
        close(jacobian.at("force"), xyz(.2, 0., 0.), "force Jacobian");
        close(jacobian.at("spring"), torch::tensor({-.04, 1.}, torch::kDouble), "spring Jacobian");
#endif
    }
}

int main(int argc, char **argv)
{
    TORCH_CHECK(argc == 2, "Provide the test output directory.");
    const std::filesystem::path dir(argv[1]);
    std::filesystem::create_directories(dir);
    check_load_registration();
    check_load_parameter_copies();
    check_solve();
    check_components(dir, torch::kCPU, 1);
    check_components(dir, torch::kCPU, 2);
    if (torch::cuda::is_available())
    {
        check_components(dir, torch::Device("cuda:0"), 1);
        std::cout << "CUDA load checks passed.\n";
    }
}
