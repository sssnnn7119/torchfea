#include "assembly_fixture.h"
#include "assembly/loads/pressure.h"
#include "controller.h"
#ifdef TORCHFEA_ENABLE_SENSITIVITY
#include "sensitivity/sensitivity_analyzer.h"
#endif
#include "part/elements/dimension3/c3d4.h"
#include "part/surface/base_surface.h"
#include "part/elements/materials/linear_elastic.h"
#include "solver/sparse_solver.h"
#include "solver/static/solver.h"

#include <c10/util/Exception.h>
#include <torch/cuda.h>

#include <barrier>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

namespace
{
    using namespace torchfea;
    /// Verifies that device-local solves leave the persistent CPU component on its original device.
    void check_cpu_model(const Component &p_component)
    {
        TORCH_CHECK(p_component.get_device().is_cpu());
    }

    /// Creates a scalar double-precision tensor for the example model.
    ///
    /// @param[in] p_x Scalar value.
    /// @return CPU float64 scalar tensor.
    torch::Tensor scalar(const double p_x)
    {
        return torch::tensor(p_x, torch::kDouble);
    }
    /// Defines an absolute pressure target for a named static step.
    ///
    /// @param[in] p_name Unique step name.
    /// @param[in] p_pressure Target inward pressure.
    /// @return Work condition containing the target pressure parameters.
    WorkCondition step(const std::string &p_name, const double p_pressure)
    {
        return {p_name, {{"p", std::make_shared<PressureParameters>(scalar(p_pressure))}}};
    }
    /// Checks numerical agreement using the finite-difference verification tolerance.
    ///
    /// @param[in] p_x Computed tensor.
    /// @param[in] p_y Reference tensor of a broadcast-compatible shape.
    void check_close(const torch::Tensor &p_x, const torch::Tensor &p_y)
    {
        TORCH_CHECK(torch::allclose(p_x, p_y, 1e-6, 1e-9), "Mismatch ", p_x, " vs ", p_y);
    }
    /// Creates the pressure model's placement, load target and zero-displacement definitions.
    ///
    /// @param[in] p_part Shared source mesh directly referenced by the placement.
    /// @return Fresh exclusive assembly inputs referencing the part and its named sets.
    AssemblyDefinition make_definition(const PartDefinition &p_part)
    {
        AssemblyDefinition definition;
        definition.add_part(torchfea::PartDefinition(p_part), "part");
        definition.add_instance(torchfea::InstanceDefinition("part", InstanceParameters()), "ins");
        definition.add_boundary(BoundaryConditionDefinition("ins", "base", std::vector<int64_t>{0, 1, 2}), "base");
        definition.add_boundary(BoundaryConditionDefinition("ins", "tip", std::vector<int64_t>{0, 1}), "guide");
        definition.add_load(PressureDefinition("ins", "face"), "p");
        return definition;
    }

    /// Checks CG stopping, Newton backend switches and load retries against Python 1bd4599.
    /// @param[in] p_mesh Single tetrahedron with one free displacement.
    /// @param[in] p_device Worker device for both the sparse system and the pressure model.
    void check_static_solver(const PartDefinition &p_mesh, const torch::Device p_device)
    {
        // A warm start with a squared relative residual of 5e-5 passes only the loose CG tolerance.
        const auto indices = torch::tensor({{0, 1}, {0, 1}}, torch::kLong).to(p_device);
        const auto values = torch::tensor({1., 3.}, torch::kDouble).to(p_device);
        auto cg = SparseSolver::from_coo(indices, values, 2, "cg");
        TORCH_CHECK(cg.m_matrix.device() == values.device());
        const auto b = torch::ones_like(values);
        const auto x0 = torch::tensor({1., .33}, values.options());
        check_close(cg.solve(b, x0, 1e-3, 1200), x0);
        check_close(cg.solve(b, x0, 1e-5, 3000), b / values);
        check_close(cg.solve(b, {}, 1e-5, 1), b * .5);
        check_close(cg.solve(b, {}, 1e-5, 2), b / values);

        FEAController controller(make_definition(p_mesh));
        auto &model = controller.initialize();
        StaticOptions options;
        options.m_worker_devices = {p_device};
        options.m_maximum_cutbacks = 1;
        const auto solve = [&](const double p_pressure)
        {
            auto solver = std::make_unique<StaticImplicitSolver>(options);
            solver->add_step(step("pressure", p_pressure));
            controller.set_solver(std::move(solver));
            return controller.solve().front();
        };
        const auto is_direct = [](const StaticResult &p_result)
        { return p_result.m_backend == "pardiso" || p_result.m_backend == "sparselu"; };

        // The initial residual is 5e-7. Limit the step so a single update cannot reach equilibrium.
        options.m_maximum_iteration = 0;
        options.m_maximum_step_length = 1e-7;
        options.m_tolerance = 1e-6;
        TORCH_CHECK(solve(3e-6).m_converged);
        options.m_tolerance = 1e-12;
        TORCH_CHECK(!solve(3e-6).m_converged);
        options.m_maximum_iteration = 100;
        const auto strict = solve(3e-6);
        TORCH_CHECK(strict.m_converged);
        check_cpu_model(model);
        TORCH_CHECK(!model.is_prepared());
        model.prepare();
        auto &local_model = model;
        local_model.apply(nullptr, strict.m_work_condition, 1.);
        TORCH_CHECK(local_model.assemble_gc_force(strict.m_gc).abs().max().item<double>() < options.m_tolerance);
        options.m_maximum_step_length = StaticOptions{}.m_maximum_step_length;
        options.m_tolerance = StaticOptions{}.m_tolerance;

        // The first quarter converges, then the next trial fails. Only the status survives.
        options.m_initial_increment = .25;
        options.m_maximum_iteration = 1;
        const auto partial = solve(.06);
        TORCH_CHECK(!partial.m_converged && !partial.m_gc.defined() && is_direct(partial));
        TORCH_CHECK(partial.m_work_condition.m_name == "pressure" &&
                    partial.m_work_condition.m_load_parameters.empty());
        check_cpu_model(model);
        TORCH_CHECK(model.is_prepared());
        check_close(model.get_load("p").get_parameter_values()[0], scalar(3e-6));

        // A full Newton step leaves enough residual for the second accelerator solve to use loose CG.
        options.m_initial_increment = 1.;
        const auto full = solve(1.5);
        TORCH_CHECK(!full.m_converged && (p_device.is_cpu() ? is_direct(full) : full.m_backend == "cg"));

        // Python checks iter_now > maximum_iteration. Stop after solves 5, 6 and 7 to see the reset.
        options.m_maximum_step_length = 1e-3;
        for (const int limit : {4, 5, 6})
        {
            options.m_maximum_iteration = limit;
            const auto failed = solve(.3);
            TORCH_CHECK(!failed.m_converged);
            TORCH_CHECK((p_device.is_cpu() || limit == 5) ? is_direct(failed) : failed.m_backend == "cg");
            TORCH_CHECK(!failed.m_gc.defined());
        }

        // Eleven small steps reject the full load. Retry at half load, then finish from that equilibrium.
        options.m_maximum_iteration = 10000;
        TORCH_CHECK(!solve(.3).m_converged);
        options.m_maximum_cutbacks = 2;
        const auto retried = solve(.3);
        TORCH_CHECK(retried.m_converged && is_direct(retried));
        check_close(retried.m_gc, scalar(-0.02600564676735468));
    }

#ifdef TORCHFEA_ENABLE_SENSITIVITY
    /// Replaces the tetrahedron's constitutive definition and keeps its topology and named sets.
    /// @param[in,out] p_definition Assembly definition for one design point.
    /// @param[in] p_modulus Young's modulus at the current design point.
    void set_modulus(AssemblyDefinition &p_definition, const torch::Tensor &p_modulus)
    {
        auto mesh = std::make_shared<PartDefinition>(*p_definition.get_parts().at("part"));
        const auto &block = *mesh->get_elements().at("block");
        const auto law = std::make_shared<LinearElasticDefinition>(LinearElasticParameters(p_modulus, scalar(.25)));
        mesh->set_element(std::make_shared<C3D4Definition>(block.m_elems, law), "block");
        p_definition.set_part(std::move(mesh), "part");
    }

    /// Checks pressure columns and a coupled two-step objective against independent equilibrium solves.
    void check_sensitivity_analyzer(const PartDefinition &p_mesh, const StaticOptions &p_options)
    {
        const auto make_model = [&](const double p_E, const double p_delta)
        {
            auto mesh = p_mesh;
            mesh.add_surface(SurfaceDefinition({{"block", {0}, 2}, {"block", {0}, 2}}), "double");
            auto definition = make_definition(mesh);
            set_modulus(definition, scalar(p_E));
            definition.add_load(PressureDefinition("ins", "double"), "q");
            auto controller = std::make_unique<FEAController>(std::move(definition), p_options);
            for (const auto &[name, pressure] : std::map<std::string, double>{{"a", .02}, {"b", .05}})
            {
                auto target = step(name, pressure + p_delta);
                target.m_load_parameters.emplace("q", std::make_shared<PressureParameters>(scalar(.01)));
                controller->get_solver().add_step(std::move(target));
            }
            for (const auto &result : controller->solve())
            {
                TORCH_CHECK(result.m_converged);
            }
            return controller;
        };
        const auto model = make_model(10., 0.);
        // Retained editable children belong to the caller, even after analysis has started.
        auto source = model->get_definition();
        auto part = std::make_shared<PartDefinition>(*source.get_parts().at("part"));
        source.set_part(part, "part");
        const StaticSensitivityAnalyzer analyzer(source, model->get_solver().get_results());
        part->m_parameters.m_nodes.mul_(2.);
        check_cpu_model(model->get_assembly());
        const auto jacobians = analyzer.get_jacobian({"b", "a"});
        // Reference values from the Python StaticImplicitSolver on this same two-load tetrahedron.
        check_close(jacobians.at("a").at("p"), scalar(-0.08417794232319405));
        check_close(jacobians.at("a").at("q"), scalar(-0.1683558846463881));
        check_close(jacobians.at("b").at("p"), scalar(-0.08482658665312563));
        check_close(jacobians.at("b").at("q"), scalar(-0.16965317330625126));
        const auto subset = analyzer.get_jacobian({"a"}, {"q"});
        TORCH_CHECK(subset.size() == 1 && subset.at("a").size() == 1);
        check_close(subset.at("a").at("q"), jacobians.at("a").at("q"));
        constexpr double h = 1e-4;
        const auto plus = make_model(10., h);
        const auto minus = make_model(10., -h);
        for (const auto &[name, loads] : jacobians)
        {
            const auto displacement = [&](const FEAController &p_controller)
            { return p_controller.get_solver().get_result(name).m_gc; };
            const auto difference = (displacement(*plus) - displacement(*minus)) / (2 * h);
            TORCH_CHECK(loads.at("p").is_cpu() && !loads.at("p").requires_grad());
            check_close(loads.at("p").select(1, 0), difference);
            check_close(loads.at("q"), 2 * loads.at("p"));
        }

        int applications = 0;
        /// @param[in,out] p_definition Private design inputs of this analysis.
        /// @param[in] p_E Differentiable modulus at the solved design point.
        const auto apply = [&](AssemblyDefinition &p_definition, const torch::Tensor &p_E)
        {
            ++applications;
            TORCH_CHECK(p_E.requires_grad() && &p_definition != &model->get_definition());
            set_modulus(p_definition, p_E);
        };
        const auto design = scalar(10.).requires_grad_(true);
        const auto gradient = analyzer.get_jacobian_sensitivity(
            {"b", "a"}, {"q", "p"}, design, apply,
            [](const auto &p_states)
            {
                const auto &a = p_states.at("a");
                const auto &b = p_states.at("b");
                const auto &assembly = a.apply();
                const auto &load = assembly.get_load("p");
                check_close(load.get_parameter_values()[0], scalar(.02));
                TORCH_CHECK(&b.apply() == &assembly);
                check_close(load.get_parameter_values()[0], scalar(.05));
                TORCH_CHECK(&a.apply().get_load("p") == &load);
                check_close(load.get_parameter_values()[0], scalar(.02));
                return (a.m_jacobian.at("p") * b.m_jacobian.at("q")).sum() + a.m_gc.sum() - b.m_gc.sum();
            });
        TORCH_CHECK(applications == 1 && !gradient.requires_grad() && !design.grad().defined());
        check_close(gradient, scalar(-0.0031535516575619013));
        const auto single = analyzer.get_sensitivity({"a"}, design, apply,
                                                     [](const auto &p_states) { return p_states.at("a").m_gc.sum(); });
        check_close(single, scalar(0.00033671176929276757));
        // A different modulus keeps the same GC length but changes the equilibrium model.
        bool mismatched_result = false;
        try
        {
            auto other_definition = model->get_definition();
            set_modulus(other_definition, scalar(11.));
            const StaticSensitivityAnalyzer other(other_definition, model->get_solver().get_results());
            other.get_jacobian({"a"});
        }
        catch (const c10::Error &error)
        {
            mismatched_result = std::string(error.what()).find("model hash") != std::string::npos;
        }
        TORCH_CHECK(mismatched_result);
        bool mismatched_design = false;
        try
        {
            analyzer.get_sensitivity({"a"}, scalar(11.), apply,
                                     [](const auto &p_states) { return p_states.at("a").m_gc.sum(); });
        }
        catch (const c10::Error &error)
        {
            mismatched_design = std::string(error.what()).find("model hash") != std::string::npos;
        }
        TORCH_CHECK(mismatched_design);
        const auto standard =
            analyzer.get_sensitivity({"a", "b"}, design, apply, [](const auto &p_states)
                                     { return p_states.at("a").m_gc.sum() - p_states.at("b").m_gc.sum(); });
        const auto evaluate = [&](const double p_E)
        {
            const auto perturbed = make_model(p_E, 0.);
            const auto &solver = perturbed->get_solver();
            const StaticSensitivityAnalyzer sensitivity(perturbed->get_definition(), solver.get_results());
            const auto jac = sensitivity.get_jacobian({"a", "b"});
            const auto delta = solver.get_result("a").m_gc.sum() - solver.get_result("b").m_gc.sum();
            return torch::stack({delta, delta + (jac.at("a").at("p") * jac.at("b").at("q")).sum()});
        };
        constexpr double dE = .001;
        const auto difference = (evaluate(10. + dE) - evaluate(10. - dE)) / (2 * dE);
        check_close(torch::stack({standard, gradient}), difference);

        // The first backward pass must count the direct design term exactly once.
        const auto modulus = [](const auto &p_states)
        {
            const auto &block = p_states.at("a").apply().get_part("part").get_element("block");
            const auto &solid = dynamic_cast<const Element3D &>(block);
            return dynamic_cast<const LinearElastic &>(solid.get_material("material_0")).get_E();
        };
        const auto with_direct = analyzer.get_sensitivity(
            {"a", "b"}, design, apply, [&](const auto &p_states)
            { return modulus(p_states) + p_states.at("a").m_gc.sum() - p_states.at("b").m_gc.sum(); });
        check_close(with_direct, standard + 1.);

        // A small Jacobian partial still contributes to the derivative in the original units.
        const auto scaled_response = [&](double scale)
        {
            return analyzer.get_jacobian_sensitivity({"a"}, {"p"}, design, apply, [scale](const auto &p_states)
                                                     { return scale * p_states.at("a").m_jacobian.at("p").sum(); });
        };
        const auto response = scaled_response(1.);
        TORCH_CHECK(response.abs().item<double>() > 0.);
        check_close(scaled_response(1e-9) * 1e9, response);

        bool missing_gc = false;
        try
        {
            analyzer.get_sensitivity({"a"}, design, apply, modulus);
        }
        catch (const c10::Error &error)
        {
            missing_gc = std::string(error.what()).find("displacement GC") != std::string::npos;
        }
        TORCH_CHECK(missing_gc);

        bool failed = false;
        try
        {
            analyzer.get_sensitivity({"a"}, design, apply, [](const auto &) -> torch::Tensor
                                     { throw std::runtime_error("objective failed"); });
        }
        catch (const std::runtime_error &)
        {
            failed = true;
        }
        TORCH_CHECK(failed);
        check_cpu_model(model->get_assembly());
        check_cpu_model(model->get_assembly().get_load("p"));
        check_close(analyzer.get_jacobian({"a"}).at("a").at("p"), jacobians.at("a").at("p"));
        const auto expect_rejected =
            [&](const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads)
        {
            try
            {
                analyzer.get_jacobian(p_steps, p_loads);
            }
            catch (const c10::Error &)
            {
                return;
            }
            TORCH_CHECK(false, "Invalid or unsolved work condition accepted.");
        };
        expect_rejected({}, {});
        expect_rejected({"a", "a"}, {});
        expect_rejected({"missing"}, {});
        expect_rejected({"a"}, {"missing"});
        expect_rejected({"a"}, {"p", "p"});
        model->get_solver().add_step({"unsolved", {}});
        expect_rejected({"unsolved"}, {});
        model->get_assembly().prepare();
        check_close(analyzer.get_jacobian({"a"}).at("a").at("p"), jacobians.at("a").at("p"));
        auto &edited = model->get_assembly().get_part("part");
        const auto mesh_snapshot = edited.m_nodes;
        const auto &pressure = dynamic_cast<const Pressure &>(model->get_assembly().get_load("p"));
        auto &law = dynamic_cast<LinearElastic &>(dynamic_cast<C3D4 &>(edited.get_element("block")).get_material());
        const auto material_snapshot = law.get_E();
        const auto repeated = analyzer.get_sensitivity({"a"}, design, apply,
                                                       [&](const auto &p_states)
                                                       {
                                                           const auto &state = p_states.at("a");
                                                           TORCH_CHECK(&state.apply().get_part("part") != &edited);
                                                           TORCH_CHECK(modulus(p_states).requires_grad());
                                                           TORCH_CHECK(!law.get_parameters().m_E.requires_grad());
                                                           check_close(law.get_parameters().m_E, design);
                                                           return state.m_gc.sum();
                                                       });
        check_close(repeated, single);
        TORCH_CHECK(edited.m_nodes.is_same(mesh_snapshot) && torch::equal(law.get_E(), material_snapshot));
        // Reapplying a different pressure leaves each saved target intact.
        auto other = step("other", .7);
        other.m_load_parameters.emplace("q", std::make_shared<PressureParameters>(scalar(.01)));
        model->get_assembly().apply(nullptr, other, 1.);
        const auto replayed = analyzer.get_jacobian({"a", "b"});
        check_close(pressure.get_parameter_values()[0], scalar(.7));
        for (const auto &name : {"a", "b"})
        {
            check_close(replayed.at(name).at("p"), jacobians.at(name).at("p"));
        }
        // The analyzer keeps the solved inputs after the controller replaces its assembly and clears results.
        model->initialize();
        TORCH_CHECK(model->get_solver().get_results().empty());
        check_close(analyzer.get_jacobian({"a"}).at("a").at("p"), jacobians.at("a").at("p"));

        FEAController empty(AssemblyDefinition{});
        empty.get_solver().add_step({"idle", {}});
        TORCH_CHECK(empty.solve().front().m_converged);
        const StaticSensitivityAnalyzer empty_analysis(empty.get_definition(), empty.get_solver().get_results());
        TORCH_CHECK(empty_analysis.get_jacobian({"idle"}).at("idle").empty());
        const auto zero = empty_analysis.get_sensitivity(
            {"idle"}, design, [](AssemblyDefinition &, const torch::Tensor &) {},
            [](const auto &p_states) { return p_states.at("idle").m_gc.sum(); });
        check_close(zero, scalar(0.));
    }
#endif
} // namespace
/// Runs the pressure model and its configured numerical checks.
///
/// @return Zero when the calculation succeeds.
int main()
{
    using namespace torchfea;
    const auto E = scalar(10.);
    const auto material = std::make_shared<LinearElasticDefinition>(LinearElasticParameters(E, scalar(.25)));
    auto X = torch::eye(3, torch::kDouble);
    X = torch::cat({torch::zeros({1, 3}, X.options()), X});
    PartDefinition mesh{PartParameters(X)};
    mesh.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material), "block");
    mesh.add_node_set({0, 1, 2}, "base");
    mesh.add_node_set({3}, "tip");
    TORCH_CHECK(mesh.add_node_set({0}, "NodeSet_0") == "NodeSet_0");
    TORCH_CHECK(mesh.add_node_set({1}) == "NodeSet_1");
    mesh.add_surface(torchfea::SurfaceDefinition({{"block", {0}, 2}}), "face");
    PartDefinition blocks{PartParameters(X)};
    for (const auto label : {0, 1})
    {
        blocks.add_element(C3D4Definition(std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material),
                           std::to_string(label));
    }
    AssemblyDefinition block_assembly;
    block_assembly.add_part(PartDefinition(std::move(blocks)), "blocks");
    const auto shared_material = block_assembly.create_component();
    shared_material->initialize();
    shared_material->prepare();
    const auto &part_blocks = shared_material->get_part("blocks");
    const auto &first = dynamic_cast<const Element3D &>(part_blocks.get_element("0"));
    const auto &second = dynamic_cast<const Element3D &>(part_blocks.get_element("1"));
    TORCH_CHECK(&first.get_material("material_0") != &second.get_material("material_0"));
    StaticOptions options;
    options.m_tolerance = 1e-12;
    options.m_initial_increment = .5;
    check_static_solver(mesh, torch::kCPU);
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    check_sensitivity_analyzer(mesh, options);
#endif
    FEAController controller(make_definition(mesh), options);
    FEAController comparison_controller(make_definition(mesh), options);
    controller.initialize().prepare();
    auto *const local_model = &controller.get_assembly();
    auto &assembly = comparison_controller.initialize();
    assembly.prepare();
    auto *const part = &assembly.get_part("part");
    auto &comparison_material =
        dynamic_cast<LinearElastic &>(dynamic_cast<C3D4 &>(part->get_element("block")).get_material());
    auto *const other = &assembly;
    const auto root = step("preload", .02);
    local_model->apply(nullptr, root, 1.);
    other->apply(nullptr, root, 1.);
    const auto q = local_model->get_initial_gc() + .04;
    TORCH_CHECK(q.numel() == 1);
    const auto full = local_model->assemble_rgc_system(q);
    TORCH_CHECK(full.m_force.numel() == 12);
    check_close(full.m_force, local_model->assemble_rgc_force(q));
    const double h = 1e-5;
    check_close(local_model->assemble_gc_force(q),
                (local_model->total_potential_energy(q + h) - local_model->total_potential_energy(q - h)) / (2 * h));
    const auto system = local_model->assemble_gc_system(q);
    check_close(system.m_values.sum(),
                (local_model->assemble_gc_force(q + h) - local_model->assemble_gc_force(q - h)) / (2 * h));
    controller.get_solver().add_step(root);
    controller.get_solver().add_step(step("close", .04), "preload");
    controller.get_solver().add_step(step("release", .01), "preload");
    const auto results = controller.solve();
    for (const auto &r : results)
    {
        TORCH_CHECK(r.m_converged);
    }
    // CPU and its indexed alias share one geometry snapshot across both workers.
    auto threaded_options = options;
    threaded_options.m_worker_devices = {torch::Device("cpu"), torch::Device("cpu:0")};
    /// @return Independent CPU solver with a repeated child and two worker slots.
    const auto make_parallel_solver = [threaded_options, root]
    {
        auto solver = std::make_unique<StaticImplicitSolver>(threaded_options);
        solver->add_step(root);
        solver->add_step(step("close", .04), "preload");
        solver->add_step(step("release", .01), "preload");
        solver->add_step(step("hold", .04), "close");
        return solver;
    };
    comparison_controller.set_solver(make_parallel_solver());
    const auto threaded = comparison_controller.solve();
    check_cpu_model(assembly);
    check_cpu_model(*part);
    check_cpu_model(part->get_element("block"));
    check_cpu_model(comparison_material);
    check_cpu_model(part->get_surface("face"));
    check_cpu_model(assembly.get_instance("ins"));
    check_cpu_model(assembly.get_load("p"));
    assembly.prepare();
    const auto &threaded_runtime = assembly;
    TORCH_CHECK(resolve_device(torch::Device("cpu:0")) == threaded_runtime.get_device());
    TORCH_CHECK(part == threaded_runtime.get_instance("ins").get_shared_part().get());
    for (size_t i = 0; i < results.size(); ++i)
    {
        TORCH_CHECK(threaded[i].m_converged);
        check_close(threaded[i].m_gc, results[i].m_gc);
    }
    check_close(threaded.back().m_gc, threaded[1].m_gc);
    auto limited = threaded_options;
    limited.m_maximum_iteration = 1;
    limited.m_maximum_cutbacks = 1;
    auto branching = std::make_unique<StaticImplicitSolver>(limited);
    branching->add_step(step("root", 0.));
    branching->add_step(step("overload", 100.), "root");
    branching->add_step(step("skipped", 0.), "overload");
    branching->add_step(step("sibling", 0.), "root");
    comparison_controller.set_solver(std::move(branching));
    const auto branches = comparison_controller.solve();
    check_cpu_model(assembly);
    TORCH_CHECK(branches[0].m_converged && !branches[1].m_converged);
    TORCH_CHECK(!branches[2].m_gc.defined() && branches[3].m_converged);

    const auto &overload = comparison_controller.get_solver().get_result("overload");
    TORCH_CHECK(!overload.m_converged && !overload.m_gc.defined());
    TORCH_CHECK(!comparison_controller.get_solver().get_result("skipped").m_gc.defined());
    check_close(comparison_controller.get_solver().get_result("sibling").m_gc, branches[3].m_gc);

    // A fresh assembly prepares the CPU local_model on its first solve.
    const auto cold_def = make_definition(mesh);
    FEAController cold_controller(cold_def, threaded_options);
    cold_controller.get_solver().add_step(root);
    TORCH_CHECK(!cold_controller.has_assembly());
    check_close(cold_controller.solve().front().m_gc, results.front().m_gc);
    check_cpu_model(cold_controller.get_assembly());

    // Map entries only apply to roots. A child inherits its parent's accepted GC.
    limited.m_initial_increment = 1.;
    limited.m_maximum_iteration = 0;
    FEAController warm(cold_def, limited);
    warm.get_solver().add_step(root);
    warm.get_solver().add_step(step("independent", .04));
    warm.get_solver().add_step(step("repeat", .02), "preload");
    warm.get_solver().add_step(step("zero", 0.));
    auto initial = results[0].m_gc.clone();
    warm.get_solver().set_initial_guess({{"independent", results[1].m_gc}, {"preload", initial}});
    initial.zero_();
    const auto restarted = warm.solve();
    for (const auto &state : restarted)
    {
        TORCH_CHECK(state.m_converged);
    }
    check_close(restarted[0].m_gc, results[0].m_gc);
    check_close(restarted[1].m_gc, results[1].m_gc);
    check_close(restarted[2].m_gc, results[0].m_gc);
    check_close(restarted[3].m_gc, torch::zeros_like(results[0].m_gc));

    // Repeated solves reuse the solver settings. Replacing the map drops omitted roots.
    const auto warm_again = warm.solve();
    TORCH_CHECK(warm_again[0].m_converged && warm_again[1].m_converged);
    warm.get_solver().set_initial_guess({{"preload", results[0].m_gc}});
    const auto partial = warm.solve();
    TORCH_CHECK(partial[0].m_converged && !partial[1].m_converged && partial[2].m_converged);

    // Resetting the guesses restores the same behavior as explicit zeros.
    warm.get_solver().set_initial_guess({});
    const auto zero_start = warm.solve();
    warm.get_solver().set_initial_guess({{"preload", warm.get_assembly().get_initial_gc()}});
    const auto explicit_zero = warm.solve();
    TORCH_CHECK(!zero_start[0].m_converged && !explicit_zero[0].m_converged);
    TORCH_CHECK(!zero_start[0].m_gc.defined() && !explicit_zero[0].m_gc.defined());

    auto invalid_target = std::make_unique<StaticImplicitSolver>(threaded_options);
    invalid_target->add_step(root);
    invalid_target->add_step({"missing-pressure", {}});
    invalid_target->add_step(step("sibling", .01), "preload");
    comparison_controller.set_solver(std::move(invalid_target));
    bool failed = false;
    try
    {
        comparison_controller.solve();
    }
    catch (const c10::Error &)
    {
        failed = true;
    }
    TORCH_CHECK(failed);
    check_cpu_model(assembly);
    check_cpu_model(comparison_material);

    // A missing load name throws in a worker. Preserve its standard exception across thread cleanup.
    auto wrong_load = std::make_unique<StaticImplicitSolver>(threaded_options);
    wrong_load->add_step({"wrong-load", {{"unknown", std::make_shared<PressureParameters>(scalar(.01))}}});
    comparison_controller.set_solver(std::move(wrong_load));
    bool missing_load = false;
    try
    {
        comparison_controller.solve();
    }
    catch (const std::out_of_range &)
    {
        missing_load = true;
    }
    TORCH_CHECK(missing_load);
    check_cpu_model(assembly);
    check_cpu_model(assembly.get_load("p"));
    check_cpu_model(comparison_material);

#ifdef TORCHFEA_ENABLE_SENSITIVITY
    const auto displacement = [](const auto &p_states)
    {
        const auto &state = p_states.at("close");
        TORCH_CHECK(state.apply().get_device().is_cpu() && state.m_gc.is_cpu());
        return state.m_gc.sum();
    };
    const StaticSensitivityAnalyzer analyzer(controller.get_definition(), results);
#endif
    std::vector<std::weak_ptr<const Component>> gpu_snapshots;
    if (torch::cuda::is_available())
    {
        // Exercise both workers' first CUDA determinant before any other GPU solve loads LibTorch's linalg kernels.
        {
            const torch::Device device("cuda:0");
            const auto identity = torch::eye(3, X.options().device(device));
            const TaskScheduler scheduler({device, device}, {{device, assembly.shallow_copy(device)}});
            std::barrier<> ready(2);
            scheduler.run({{step("first", .02), {}}, {step("second", .04), {}}},
                          [&](Assembly &, size_t, const std::string &)
                          {
                              ready.arrive_and_wait();
                              check_close(torch::det(identity).cpu(), scalar(1.));
                              return true;
                          });
        }
        check_static_solver(mesh, torch::Device("cuda:0"));
        threaded_options.m_worker_devices = {torch::Device("cuda"), torch::Device("cuda:0")};
        comparison_controller.set_solver(std::make_unique<StaticImplicitSolver>(threaded_options));
        auto &accelerator = comparison_controller.get_solver();
        accelerator.add_step(root);
        accelerator.add_step(step("close", .04), "preload");
        accelerator.add_step(step("release", .01), "preload");
        const auto gpu = comparison_controller.solve();
        for (size_t i = 0; i < results.size(); ++i)
        {
            TORCH_CHECK(gpu[i].m_converged && gpu[i].m_gc.is_cpu() && gpu[i].m_execution_device.is_cuda());
            TORCH_CHECK(accelerator.get_result(accelerator.get_step_names()[i]).m_gc.is_cpu());
            check_close(gpu[i].m_gc, results[i].m_gc);
        }
        check_cpu_model(assembly);
        check_cpu_model(*part);
#ifdef TORCHFEA_ENABLE_SENSITIVITY
        const StaticSensitivityAnalyzer gpu_analyzer(comparison_controller.get_definition(), gpu);
        const auto gpu_gradient = gpu_analyzer.get_sensitivity({"close"}, E, set_modulus, displacement);
        TORCH_CHECK(gpu_gradient.is_cpu());
        check_close(gpu_gradient, analyzer.get_sensitivity({"close"}, E, set_modulus, displacement));
        const auto gpu_jacobian = gpu_analyzer.get_jacobian({"close"}).at("close").at("p");
        TORCH_CHECK(gpu_jacobian.is_cpu());
        check_close(gpu_jacobian, analyzer.get_jacobian({"close"}).at("close").at("p"));
        const auto jacobian_norm = [](const auto &p_states)
        {
            const auto &state = p_states.at("close");
            TORCH_CHECK(state.apply().get_device().is_cpu() && state.m_gc.is_cpu());
            TORCH_CHECK(state.m_jacobian.at("p").is_cpu());
            return state.m_jacobian.at("p").square().sum();
        };
        const auto cpu_dy = analyzer.get_jacobian_sensitivity({"close"}, {"p"}, E, set_modulus, jacobian_norm);
        const auto gpu_dy = gpu_analyzer.get_jacobian_sensitivity({"close"}, {"p"}, E, set_modulus, jacobian_norm);
        TORCH_CHECK(gpu_dy.is_cpu());
        check_close(cpu_dy, gpu_dy);
        std::cout << "CUDA static sensitivity and load Jacobian checks passed.\n";
#endif

        // Mix CPU and available GPUs in one task pool, then inspect each prepared tree.
        threaded_options.m_worker_devices = {torch::kCPU, torch::Device("cuda:0")};
        if (torch::cuda::device_count() > 1)
        {
            threaded_options.m_worker_devices.emplace_back("cuda:1");
        }
        auto mixed = std::make_unique<StaticImplicitSolver>(threaded_options);
        mixed->add_step(root);
        mixed->add_step(step("close", .04), "preload");
        mixed->add_step(step("release", .01), "preload");
        comparison_controller.set_solver(std::move(mixed));
        const auto mixed_results = comparison_controller.solve();
        for (size_t i = 0; i < results.size(); ++i)
        {
            TORCH_CHECK(mixed_results[i].m_converged);
            check_close(mixed_results[i].m_gc, results[i].m_gc);
        }
        check_cpu_model(assembly);
        check_cpu_model(*part);
        check_cpu_model(comparison_material);
        assembly.prepare();
        for (const auto device : threaded_options.m_worker_devices)
        {
            const auto local = assembly.shallow_copy(device);
            const auto &tree = *local;
            TORCH_CHECK(tree.get_device() == device && tree.get_part("part").m_nodes.device() == device);
            TORCH_CHECK(&tree.get_part("part") == tree.get_instance("ins").get_shared_part().get());
            if (device.is_cuda())
            {
                gpu_snapshots.emplace_back(local);
                gpu_snapshots.emplace_back(tree.get_part("part").get_element("block").shared_from_this());
                gpu_snapshots.emplace_back(tree.get_part("part").get_surfaces("face").front());
            }
        }
    }
    auto separate = std::make_unique<StaticImplicitSolver>(options);
    separate->add_step(root);
    separate->add_step(step("release", .01), "preload");
    comparison_controller.set_solver(std::move(separate));
    check_close(results[2].m_gc, comparison_controller.solve().back().m_gc);
    for (const auto &snapshot : gpu_snapshots)
    {
        TORCH_CHECK(snapshot.expired(), "CPU solve retained a preceding GPU local_model.");
    }
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    const auto grad = analyzer.get_sensitivity({"close"}, E, set_modulus, displacement);
    comparison_controller.set_solver(make_parallel_solver());
    const auto parallel_results = comparison_controller.solve();
    TORCH_CHECK(parallel_results[1].m_converged);
    const StaticSensitivityAnalyzer parallel_analyzer(comparison_controller.get_definition(), parallel_results);
    const auto parallel_gradient = parallel_analyzer.get_sensitivity({"close"}, E, set_modulus, displacement);
    check_close(grad, parallel_gradient);
    const auto repeated = analyzer.get_sensitivity({"close"}, E, set_modulus, displacement);
    check_close(grad, repeated);
    TORCH_CHECK(!grad.requires_grad() && !results[1].m_gc.requires_grad());
    const auto backend = controller.get_solver().get_linear_solver_backend();
    TORCH_CHECK(backend == "pardiso" || backend == "sparselu");
    auto independent = std::make_unique<StaticImplicitSolver>(options);
    independent->add_step(step("close", .04));
    comparison_controller.set_solver(std::move(independent));
    const auto perturb = [&](const double p_delta)
    {
        set_modulus(comparison_controller.get_definition(), scalar(10. + p_delta));
        comparison_controller.initialize();
        const auto result = comparison_controller.solve().front();
        TORCH_CHECK(result.m_converged);
        return result.m_gc;
    };
    // Resolve the displacement difference above the Newton stopping error.
    const double design_step = .005;
    const auto plus = perturb(design_step);
    const auto minus = perturb(-design_step);
    check_close(grad, (plus - minus) / (2 * design_step));
    set_modulus(comparison_controller.get_definition(), E);
    const auto scale = scalar(1.1);
    /// @param[in,out] p_definition Assembly receiving the scaled reference mesh.
    /// @param[in] p_scale Stretch along the x direction.
    const auto place = [&](AssemblyDefinition &p_definition, const torch::Tensor &p_scale)
    { p_definition.set_part_parameters("part", PartParameters(X * torch::stack({p_scale, scalar(1.), scalar(1.)}))); };
    const auto reaction = [](const Assembly &p_assembly, const torch::Tensor &p_gc)
    { return p_assembly.assemble_rgc_force(p_gc).reshape({-1, 3})[0][2]; };
    place(comparison_controller.get_definition(), scale);
    comparison_controller.initialize();
    comparison_controller.set_solver(std::make_unique<StaticImplicitSolver>(options));
    auto &shape_solver = comparison_controller.get_solver();
    shape_solver.add_step(root);
    TORCH_CHECK(comparison_controller.solve().front().m_converged);
    const StaticSensitivityAnalyzer shape_analyzer(comparison_controller.get_definition(), shape_solver.get_results());
    const auto shape_grad = shape_analyzer.get_sensitivity({"preload"}, scale, place,
                                                           [&](const auto &p_states)
                                                           {
                                                               const auto &state = p_states.at("preload");
                                                               return reaction(state.apply(), state.m_gc);
                                                           });
    const auto shape_value = [&](const double p_delta)
    {
        place(comparison_controller.get_definition(), scale.detach() + p_delta);
        auto &placed = comparison_controller.initialize();
        const auto result = comparison_controller.solve().front();
        TORCH_CHECK(result.m_converged);
        placed.prepare();
        placed.apply(nullptr, result.m_work_condition, 1.);
        return reaction(placed, result.m_gc);
    };
    const auto high = shape_value(design_step);
    const auto low = shape_value(-design_step);
    TORCH_CHECK(shape_grad.abs().item<double>() > 1e-6);
    check_close(shape_grad, (high - low) / (2 * design_step));
#endif
    AssemblyDefinition invalid_definition;
    invalid_definition.add_instance(InstanceDefinition("missing"), "ins");
    bool rejected = false;
    try
    {
        invalid_definition.create_component();
    }
    catch (const std::out_of_range &)
    {
        rejected = true;
    }
    TORCH_CHECK(rejected);
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    // The last perturbed geometry remains in the definition through solver replacement.
    const auto final_parameters = comparison_controller.get_assembly().get_part("part").get_parameters();
    comparison_controller.get_definition().set_part_parameters("part", final_parameters);
    auto solver = std::make_unique<StaticImplicitSolver>(options);
    solver->add_step(root);
    const auto shape_gc = shape_solver.get_result("preload").m_gc;
    comparison_controller.set_solver(std::move(solver));
    comparison_controller.initialize();
    const auto owned_result = comparison_controller.solve().front();
    TORCH_CHECK(owned_result.m_converged);
    check_close(owned_result.m_gc, shape_gc);
    std::cout << "Static equilibrium, force, tangent, branches and adjoint verified.\n";
#else
    std::cout << "Static equilibrium, force, tangent and branches verified.\n";
#endif
}
