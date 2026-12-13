#include "assembly/loads/pressure.h"
#include "assembly/loads/single_dof_joint.h"
#include "controller.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/materials/arruda_boyce.h"
#include "part/elements/materials/linear_elastic.h"
#include "serialization/definition.h"

#include <fstream>

namespace
{
    using namespace torchfea;

    /// Checks that invalid archives cannot be decoded as a different model or result.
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

    /// Checks that both Arruda-Boyce volume modes survive a material round trip.
    void check_volume_modes()
    {
        const auto &materials = archive::registry().m_materials;
        for (const bool abaqus : {false, true})
        {
            const ArrudaBoyceParameters parameters(torch::tensor(1.), torch::tensor(8.), torch::tensor(15.));
            archive::Writer current;
            materials.write(current, ArrudaBoyceDefinition(parameters, abaqus));
            archive::Reader restored(current.m_data);
            const auto law = materials.read(restored);
            restored.finish();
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
    definition.add_instance(InstanceDefinition(
        "part", InstanceParameters(torch::tensor({0., 0., .15}, torch::kDouble))), "ins");
    definition.add_load(PressureDefinition("ins", "face"), "p");
    definition.add_boundary(BoundaryConditionDefinition("ins", "base", {0, 1, 2}), "base");
    definition.add_boundary(BoundaryConditionDefinition("ins", "tip", {0, 1}), "guide");

    // Generated names start at zero per type and skip explicit names.
    auto copy = definition;
    const PressureDefinition pressure("ins", "face");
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
    FEAController controller(definition, options);
    auto &solver = controller.get_solver();
    solver.add_step(step("root", 0.));
    solver.add_step(step("partial", .06));
    solver.add_step(step("skipped", .04), "partial");
    solver.add_step(step("sibling", 0.), "root");
    controller.save_model(model_path);
    TORCH_CHECK(!controller.has_assembly());
    const auto original = FEAController::load_model(model_path);
    TORCH_CHECK(original->get_solver().get_options().m_worker_devices == options.m_worker_devices);
    const auto loaded = FEAController::load_model(model_path, {torch::kCPU});
    const auto &restored = loaded->get_solver();
    TORCH_CHECK(restored.get_step_names() == solver.get_step_names());
    TORCH_CHECK(!restored.get_parent("root") && !restored.get_parent("partial"));
    TORCH_CHECK(restored.get_parent("sibling") == "root" && restored.get_parent("skipped") == "partial");
    TORCH_CHECK(restored.get_options().m_initial_increment == .25 && restored.get_results().empty());
    const auto &part = *loaded->get_definition().get_parts().at("part");
    const auto &elastic = dynamic_cast<const LinearElasticDefinition &>(*part.get_elements().at("tet")->get_materials().at("material_0"));
    const auto &E = elastic.m_parameters.m_E;
    TORCH_CHECK(E.scalar_type() == torch::kFloat && E.equal(modulus) && !E.requires_grad());
    const auto &placement = loaded->get_definition().get_instances().at("ins")->m_parameters;
    TORCH_CHECK(!placement.m_rotation.defined() && placement.m_translation[2].item<double>() == .15);
    const auto results = loaded->solve();
    TORCH_CHECK(results.size() == 4 && results[0].m_converged && results[3].m_converged);
    TORCH_CHECK(!results[1].m_converged && results[1].m_factor == .25 && results[1].m_gc.defined());
    TORCH_CHECK(!results[2].m_gc.defined());
    const auto &target = dynamic_cast<const PressureParameters &>(*restored.get_step("partial").m_load_parameters.at("p"));
    target.m_pressure.fill_(99.);
    for (const auto &result : results)
    {
        result.save(result_path);
        const auto state = StaticResult::load(result_path);
        TORCH_CHECK(state.m_work_condition.m_name == result.m_work_condition.m_name);
        TORCH_CHECK(state.m_factor == result.m_factor && state.m_converged == result.m_converged);
        TORCH_CHECK(state.m_backend == result.m_backend && state.m_execution_device == result.m_execution_device);
        TORCH_CHECK(state.m_gc.defined() == result.m_gc.defined());
        if (state.m_gc.defined())
        {
            TORCH_CHECK(state.m_gc.is_cpu() && state.m_gc.equal(result.m_gc) && !state.m_gc.requires_grad());
        }
        if (state.m_work_condition.m_name == "partial")
        {
            const auto &pressure = dynamic_cast<const PressureParameters &>(*state.m_work_condition.m_load_parameters.at("p"));
            TORCH_CHECK(pressure.m_pressure.item<double>() == .06);
        }
    }
    const auto &returned = results[1].m_work_condition.m_load_parameters.at("p");
    dynamic_cast<const PressureParameters &>(*returned).m_pressure.fill_(88.);
    const auto &saved = restored.get_result("partial").m_work_condition.m_load_parameters.at("p");
    TORCH_CHECK(dynamic_cast<const PressureParameters &>(*saved).m_pressure.item<double>() == .06);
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
