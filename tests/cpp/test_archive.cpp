#include "assembly/boundarys/boundary_condition.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/single_dof_joint.h"
#include "assembly/loads/spring_rp_point.h"
#include "controller.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/element_energy.h"
#include "part/elements/materials/arruda_boyce.h"
#include "part/elements/materials/linear_elastic.h"
#include "serialization/archive.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string_view>
#include <typeinfo>

namespace
{
    using namespace torchfea;
    constexpr std::string_view format = "TorchFEA.Model.7"; ///< Expected binary model version.

    /// Checks that invalid archives cannot be decoded as a different model or result.
    /// @param[in] p_load Operation expected to reject a malformed record.
    void rejects(const auto &p_load)
    {
        try
        {
            p_load();
        }
        catch (const std::exception &)
        {
            return;
        }
        TORCH_CHECK(false, "An invalid archive was accepted.");
    }

    /// Checks that concrete and base definitions produce identical tagged records.
    ///
    /// @tparam Family Base definition responsible for selecting the concrete reader.
    /// @param[in] p_definition Concrete definition with its initial inputs.
    /// @param[in] p_tag Expected persistent type name.
    /// @return Record restored through the family interface.
    template <class Family>
    std::shared_ptr<const Family> check_definition(const auto &p_definition, const std::string_view p_tag)
    {
        archive::Writer output;
        p_definition.serialize(output);
        TORCH_CHECK(archive::Reader(output.m_data).text() == p_tag);
        archive::Reader input(output.m_data);
        const auto restored = Family::deserialize(input);
        TORCH_CHECK(restored, "Expected a definition for ", p_tag);
        input.finish();
        archive::Writer copy;
        const ComponentDefinition &record = *restored;
        TORCH_CHECK(typeid(record) == typeid(p_definition));
        record.serialize(copy);
        TORCH_CHECK(copy.m_data == output.m_data);
        return restored;
    }

    /// Checks that an unknown tag and a tag from another family each yield an empty pointer.
    ///
    /// @param[in] p_deserialize Family reader positioned at a type tag.
    /// @param[in] p_other_tag Valid type name from another definition family.
    void check_unknown_definition(const auto &p_deserialize, const std::string_view p_other_tag)
    {
        archive::Writer output;
        output.text("Unknown");
        output.text(p_other_tag);
        archive::Reader input(output.m_data);
        TORCH_CHECK(p_deserialize(input) == nullptr);
        TORCH_CHECK(p_deserialize(input) == nullptr);
        input.finish();
    }

    /// Verifies that failed records preserve the nesting budget of later records.
    void check_depth_after_failure()
    {
        const LinearElasticDefinition invalid(
            LinearElasticParameters(torch::tensor(1, torch::kLong), torch::tensor(.25)));
        archive::Writer output;
        archive::Writer input;
        for (int i = 0; i < 65; ++i)
        {
            rejects([&] { invalid.serialize(output); });
            output.m_data.clear();
            input.text("LinearElastic");
            input.text("invalid-dtype");
        }
        LinearElasticDefinition(LinearElasticParameters(torch::tensor(1.), torch::tensor(.25))).serialize(output);
        input.m_data += output.m_data;
        archive::Reader reader(input.m_data);
        for (int i = 0; i < 65; ++i)
        {
            rejects([&] { MaterialDefinition::deserialize(reader); });
        }
        const auto value = MaterialDefinition::deserialize(reader);
        TORCH_CHECK(dynamic_cast<const LinearElasticDefinition &>(*value).m_parameters.m_E.item<double>() == 1.);
        reader.finish();
    }

    /// Checks the single-vector work-condition layout independently of any assembly.
    void check_condition()
    {
        rejects([] { PressureParameters invalid(torch::tensor(1, torch::kLong)); });
        auto spring = std::make_shared<SpringRpPointParameters>(torch::tensor(2.), torch::tensor({1., 2., 3.}),
                                                                torch::tensor(4.).requires_grad_(true));
        const WorkCondition step{"step", {{"ground", spring}}};
        archive::Writer output;
        step.serialize(output);

        archive::Reader fields(output.m_data);
        TORCH_CHECK(fields.text() == "step" && fields.count() == 1 && fields.text() == "ground");
        TORCH_CHECK(fields.text() == "SpringRpPoint" && fields.tensor().equal(spring->m_values));
        fields.finish();

        archive::Reader input(output.m_data);
        const auto restored = WorkCondition::deserialize(input);
        input.finish();
        const auto &copy = dynamic_cast<const SpringRpPointParameters &>(*restored.m_load_parameters.at("ground"));
        TORCH_CHECK(copy.m_values.equal(spring->m_values) && !copy.m_values.requires_grad());
        spring->set_rest_length({});
        TORCH_CHECK(!spring->get_rest_length().defined() && copy.get_rest_length().item<double>() == 4.);

        output.m_data.at(output.m_data.find("SpringRpPoint")) = 'X';
        archive::Reader unrecognized(output.m_data);
        const auto unknown = WorkCondition::deserialize(unrecognized);
        TORCH_CHECK(unknown.m_name.empty() && unknown.m_load_parameters.empty());

        // Known parameter types require their declared vector lengths.
        for (const auto &tag : {"Pressure", "SpringRpPoint"})
        {
            archive::Writer bad;
            bad.text("step");
            bad.integer(1);
            bad.text("load");
            bad.text(tag);
            bad.tensor(torch::zeros({2}, torch::kDouble));
            archive::Reader malformed(bad.m_data);
            rejects([&] { WorkCondition::deserialize(malformed); });
        }
        rejects([&] { WorkCondition{"step", {{"missing", nullptr}}}.serialize(output); });
        spring->m_values = torch::tensor({1}, torch::kLong);
        rejects([&] { step.serialize(output); });
    }

    /// Checks that an unknown material tag propagates through the element, part and assembly.
    ///
    /// @param[in] p_path Valid model containing a linear elastic material.
    void check_unknown_material(const std::filesystem::path &p_path)
    {
        auto members = archive::load(p_path, format, {"definition", "solver", "model_hash"});
        auto &definition = members.at("definition");
        definition.at(definition.find("LinearElastic")) = 'X';
        const auto path = p_path.parent_path() / "unknown_material.tfea";
        archive::save(path, {{"format", format},
                             {"definition", definition},
                             {"solver", members.at("solver")},
                             {"model_hash", members.at("model_hash")}});
        TORCH_CHECK(FEAController::load_model(path) == nullptr);
    }

    /// Checks that both Arruda-Boyce volume modes survive a material round trip.
    void check_volume_modes()
    {
        for (const bool abaqus : {false, true})
        {
            const ArrudaBoyceParameters parameters(torch::tensor(1.), torch::tensor(8.), torch::tensor(15.));
            const auto law =
                check_definition<MaterialDefinition>(ArrudaBoyceDefinition(parameters, abaqus), "ArrudaBoyce");
            const auto &definition = dynamic_cast<const ArrudaBoyceDefinition &>(*law);
            TORCH_CHECK(definition.m_abaqus_volume == abaqus);
            TORCH_CHECK(definition.m_parameters.m_N.item<double>() == 8.);
        }
    }

    /// @param[in] p_name Registered step name.
    /// @param[in] p_value Pressure magnitude.
    /// @return One absolute target for the pressure surface.
    WorkCondition step(const std::string &p_name, const double p_value)
    {
        return {p_name, {{"p", std::make_shared<PressureParameters>(torch::tensor(p_value, torch::kDouble))}}};
    }
}

int main(int argc, char **argv)
{
    using namespace torchfea;
    // Built-in component readers are registered before the first archive is opened.
    TORCH_CHECK(!ElementDefinition::register_type<C3D4Definition>());
    TORCH_CHECK(!MaterialDefinition::register_type<LinearElasticDefinition>());
    TORCH_CHECK(!ConstraintDefinition::register_type<CoupleDefinition>());
    TORCH_CHECK(!BoundaryDefinition::register_type<BoundaryConditionDefinition>());
    check_unknown_definition(ElementDefinition::deserialize, "LinearElastic");
    check_unknown_definition(MaterialDefinition::deserialize, "C3D4");
    check_unknown_definition(ElementEnergyDefinition::deserialize, "Pressure");
    check_unknown_definition(LoadDefinition::deserialize, "Couple");
    check_unknown_definition(ConstraintDefinition::deserialize, "BoundaryCondition");
    check_unknown_definition(BoundaryDefinition::deserialize, "Pressure");
    check_depth_after_failure();
    check_condition();
    check_volume_modes();
    TORCH_CHECK(argc == 2, "Provide the test output directory.");
    const std::filesystem::path directory(argv[1]);
    std::filesystem::create_directories(directory);
    const auto model_path = directory / "model.tfea";
    const auto result_path = directory / "step.tres";
    const auto nodes = torch::cat({torch::zeros({1, 3}, torch::kDouble), torch::eye(3, torch::kDouble)});
    const auto modulus = torch::tensor({{10.f}}, torch::kFloat).requires_grad_(true);
    C3D4Definition tet(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}});
    const LinearElasticDefinition material(LinearElasticParameters(modulus, torch::tensor(.25, torch::kDouble)));
    TORCH_CHECK(tet.add_material(material, {}, std::vector<int64_t>{0}) == "material_0");
    PartDefinition mesh{PartParameters(nodes)};
    mesh.add_element(tet, "tet");
    mesh.set_node_set({0, 1, 2}, "base");
    mesh.set_node_set({3}, "tip");
    mesh.add_surface(SurfaceDefinition({{"tet", {0}, 2}}), "face");

    AssemblyDefinition definition;
    definition.add_part(std::move(mesh), "part");
    definition.add_instance(
        InstanceDefinition("part", InstanceParameters(torch::tensor({0., 0., .15}, torch::kDouble))), "ins");
    const PressureDefinition pressure("ins", "face");
    const BoundaryConditionDefinition base("ins", "base", {0, 1, 2});
    definition.add_load(pressure, "p");
    definition.add_boundary(base, "base");
    definition.add_boundary(BoundaryConditionDefinition("ins", "tip", {0, 1}), "guide");

    check_definition<ElementDefinition>(tet, "C3D4");
    check_definition<LoadDefinition>(pressure, "Pressure");
    check_definition<BoundaryDefinition>(base, "BoundaryCondition");
    check_definition<ConstraintDefinition>(CoupleDefinition("ins", "tip", "rp"), "Couple");

    // Generated names start at zero per type and skip explicit names.
    auto copy = definition;
    TORCH_CHECK(copy.add_reference_point(ReferencePointDefinition(
                    ReferencePointParameters(torch::zeros({3}, torch::kDouble)))) == "ReferencePoint_0");
    TORCH_CHECK(copy.add_load(SingleDoFJointDefinition("a", "b")) == "SingleDoFJoint_0");
    TORCH_CHECK(copy.add_load(pressure) == "Pressure_0");
    copy.add_load(pressure, "Pressure_1");
    TORCH_CHECK(copy.add_load(pressure) == "Pressure_2");
    rejects([&] { copy.add_load(pressure, "Pressure_1"); });
    PartDefinition extra{PartParameters(nodes)};
    TORCH_CHECK(extra.add_element(tet) == "C3D4_0");

    // A CPU-only machine can edit an archive from another device and choose its own workers.
    StaticOptions options;
    options.m_worker_devices = {torch::Device("cuda:2")};
    options.m_maximum_iteration = 1;
    options.m_maximum_cutbacks = 1;
    options.m_initial_increment = .25;
    // Every work condition carries its own values, including children with unchanged loads.
    FEAController incomplete(definition);
    incomplete.get_solver().add_step(step("start", .01));
    incomplete.get_solver().add_step({"child", {}}, "start");
    rejects([&] { incomplete.save_model(model_path); });

    FEAController controller(definition, options);
    auto &solver = controller.get_solver();
    controller.save_model(directory / "empty.tfea");
    solver.add_step(step("root", 0.));
    solver.add_step(step("partial", .06));
    solver.add_step(step("skipped", .04), "partial");
    solver.add_step(step("sibling", .001), "root");
    solver.add_step(step("child", .061), "sibling");
    controller.save_model(model_path);
    // Work conditions belong entirely to the solver member.
    const auto fields = archive::load(model_path, format, {"definition", "solver", "model_hash"});
    const auto empty_fields = archive::load(directory / "empty.tfea", format, {"definition", "solver", "model_hash"});
    TORCH_CHECK(fields.at("definition") == empty_fields.at("definition"));
    TORCH_CHECK(fields.at("solver") != empty_fields.at("solver"));
    TORCH_CHECK(!fields.at("model_hash").empty() && fields.at("model_hash") == empty_fields.at("model_hash"));
    TORCH_CHECK(FEAController::load_model(directory / "empty.tfea")->get_solver().get_step_count() == 0);
    rejects([&] { archive::load(model_path, format, {"work_conditions"}); });
    TORCH_CHECK(!controller.has_assembly());
    check_unknown_material(model_path);
    const auto original = FEAController::load_model(model_path);
    TORCH_CHECK(original->get_solver().get_options().m_worker_devices == options.m_worker_devices);
    const auto loaded = FEAController::load_model(model_path, {torch::kCPU});
    const auto &restored = loaded->get_solver();
    TORCH_CHECK(loaded->get_definition().get_loads().contains("p"));
    for (const auto &name : solver.get_step_names())
    {
        const auto &parameters = restored.get_step(name).m_load_parameters;
        TORCH_CHECK(parameters.size() == 1);
        TORCH_CHECK(parameters.at("p")->m_values.equal(solver.get_step(name).m_load_parameters.at("p")->m_values));
    }
    TORCH_CHECK(restored.get_options().m_worker_devices == std::vector<torch::Device>{torch::kCPU});
    TORCH_CHECK(restored.get_step_names() == solver.get_step_names());
    TORCH_CHECK(!restored.get_parent("root") && !restored.get_parent("partial"));
    TORCH_CHECK(restored.get_parent("sibling") == "root" && restored.get_parent("skipped") == "partial");
    TORCH_CHECK(restored.get_options().m_initial_increment == .25 && restored.get_results().empty());
    const auto &part = *loaded->get_definition().get_parts().at("part");
    const auto &elastic =
        dynamic_cast<const LinearElasticDefinition &>(*part.get_elements().at("tet")->get_materials().at("material_0"));
    const auto &E = elastic.m_parameters.m_E;
    TORCH_CHECK(E.scalar_type() == torch::kFloat && E.equal(modulus) && !E.requires_grad());
    const auto &placement = loaded->get_definition().get_instances().at("ins")->m_parameters;
    TORCH_CHECK(!placement.m_rotation.defined() && placement.m_translation[2].item<double>() == .15);
    const auto results = loaded->solve();
    TORCH_CHECK(results.size() == 5 && results[0].m_converged && results[3].m_converged);
    TORCH_CHECK(!results[1].m_converged && results[1].m_factor == .25 && results[1].m_gc.defined());
    TORCH_CHECK(!results[2].m_gc.defined());
    TORCH_CHECK(!results[4].m_converged && results[4].m_gc.defined());
    auto replay = loaded->get_definition().create_component();
    replay->initialize();
    replay->prepare();
    const auto &target =
        dynamic_cast<const PressureParameters &>(*restored.get_step("partial").m_load_parameters.at("p"));
    target.m_values.fill_(99.);
    for (const auto &result : results)
    {
        result.save(result_path);
        const auto state = StaticResult::load(result_path);
        TORCH_CHECK(state.m_model_hash == fields.at("model_hash") && state.m_model_hash == result.m_model_hash);
        TORCH_CHECK(state.m_model_hash == restored.get_result(state.m_work_condition.m_name).m_model_hash);
        TORCH_CHECK(state.m_work_condition.m_name == result.m_work_condition.m_name);
        TORCH_CHECK(state.m_factor == result.m_factor && state.m_converged == result.m_converged);
        TORCH_CHECK(state.m_backend == result.m_backend && state.m_execution_device == result.m_execution_device);
        TORCH_CHECK(state.m_gc.defined() == result.m_gc.defined());
        if (state.m_gc.defined())
        {
            TORCH_CHECK(state.m_gc.is_cpu() && state.m_gc.equal(result.m_gc) && !state.m_gc.requires_grad());
            TORCH_CHECK(state.get_accepted_condition().m_name == state.m_work_condition.m_name);
            // Replay the accepted load directly, even for a child whose parent had nonzero pressure.
            replay->apply(nullptr, state.get_accepted_condition(), 1.);
            TORCH_CHECK(replay->assemble_gc_force(state.m_gc).abs().max().item<double>() < options.m_tolerance);
        }
        else
        {
            TORCH_CHECK(state.get_accepted_condition().m_name.empty());
        }
        if (state.m_work_condition.m_name == "partial")
        {
            const auto &pressure =
                dynamic_cast<const PressureParameters &>(*state.m_work_condition.m_load_parameters.at("p"));
            TORCH_CHECK(pressure.get_pressure().item<double>() == .06);
        }
        if (state.m_work_condition.m_name == "child")
        {
            const auto &parameters = state.get_accepted_condition().m_load_parameters.at("p");
            TORCH_CHECK(std::abs(parameters->m_values.item<double>() - (.001 + state.m_factor * .06)) < 1e-12);
        }
    }
    results[1].get_accepted_condition().m_load_parameters.at("p")->m_values.fill_(88.);
    const auto &accepted = restored.get_result("partial").get_accepted_condition();
    TORCH_CHECK(accepted.m_load_parameters.at("p")->m_values.item<double>() == .015);
    const auto &returned = results[1].m_work_condition.m_load_parameters.at("p");
    dynamic_cast<const PressureParameters &>(*returned).m_values.fill_(88.);
    const auto &saved = restored.get_result("partial").m_work_condition.m_load_parameters.at("p");
    TORCH_CHECK(dynamic_cast<const PressureParameters &>(*saved).get_pressure().item<double>() == .06);
    // A malformed parameter type in a later step invalidates the entire controller.
    auto records = fields.at("solver");
    records.at(records.rfind("Pressure")) = 'X';
    const auto bad_path = directory / "unknown_parameter.tfea";
    archive::save(bad_path, {{"format", format},
                             {"definition", fields.at("definition")},
                             {"solver", records},
                             {"model_hash", fields.at("model_hash")}});
    TORCH_CHECK(!FEAController::load_model(bad_path));
    rejects([&] { StaticResult::load(model_path); });
    rejects([&] { FEAController::load_model(result_path); });
    std::ofstream(result_path, std::ios::binary) << "broken";
    rejects([&] { StaticResult::load(result_path); });

    FEAController empty(AssemblyDefinition{});
    empty.get_solver().add_step({"empty", {}});
    empty.solve().front().save(result_path);
    const auto zero = StaticResult::load(result_path);
    TORCH_CHECK(zero.m_gc.defined() && zero.m_gc.numel() == 0 && zero.m_converged);
}
