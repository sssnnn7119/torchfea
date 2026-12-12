#include "assembly/loads/pressure.h"
#include "controller.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/surfaces/base_surface.h"
#include "part/elements/materials/linear_elastic.h"
#include "solver/static/solver.h"

#include <c10/util/Exception.h>
#include <torch/cuda.h>

#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

namespace
{
    using namespace torchfea;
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
        return {p_name, {{"p", std::make_shared<PressureParameters>(scalar(p_pressure))}}, {}};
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
        definition.m_parts_def.emplace("part", std::make_shared<torchfea::PartDefinition>(p_part));
        definition.m_instances_def.emplace(
            "ins", std::make_shared<torchfea::InstanceDefinition>("part", InstanceParameters()));
        definition.m_boundaries_def.emplace("base", std::make_shared<BoundaryConditionDefinition>(
                                                              "ins", "base", std::vector<int64_t>{0, 1, 2}));
        definition.m_boundaries_def.emplace("guide", std::make_shared<BoundaryConditionDefinition>(
                                                               "ins", "tip", std::vector<int64_t>{0, 1}));
        definition.m_loads_def.emplace("p", std::make_shared<PressureDefinition>("ins", "face"));
        return definition;
    }
}  // namespace
/// Runs the pressure model and its configured numerical checks.
///
/// @return Zero when the calculation succeeds.
int main()
{
    using namespace torchfea;
    const auto E = scalar(10.);
    const auto material =
        std::make_shared<LinearElasticDefinition>(LinearElasticParameters(E, scalar(.25)));
    auto X = torch::eye(3, torch::kDouble);
    X = torch::cat({torch::zeros({1, 3}, X.options()), X});
    PartDefinition mesh{PartParameters(X)};
    mesh.m_elements_def.emplace(
        "block", std::make_shared<C3D4Definition>(
                     std::vector<int64_t>{0}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material));
    mesh.m_node_sets.emplace("base", std::vector<int64_t>{0, 1, 2});
    mesh.m_node_sets.emplace("tip", std::vector<int64_t>{3});
    mesh.m_surfaces.emplace("face", std::vector<std::pair<std::vector<int64_t>, int64_t>>{{{0}, 2}});
    PartDefinition blocks{PartParameters(X)};
    for (const auto label : {0, 1})
    {
        blocks.m_elements_def.emplace(
            std::to_string(label),
            std::make_shared<C3D4Definition>(
                std::vector<int64_t>{label}, std::vector<std::vector<int64_t>>{{0, 1, 2, 3}}, material));
    }
    const auto shared_material = blocks.create_component();
    TORCH_CHECK(shared_material);
    shared_material->build_runtimes();
    const auto &elements = shared_material->get_runtime(torch::kCPU).m_elements_runtime;
    const auto &first = dynamic_cast<const SolidElementRuntime &>(*elements.at("0"));
    const auto &second = dynamic_cast<const SolidElementRuntime &>(*elements.at("1"));
    TORCH_CHECK(first.m_material_runtime != second.m_material_runtime);
    StaticOptions options;
    options.m_tolerance = 1e-12;
    options.m_initial_increment = .5;
    FEAController controller(make_definition(mesh), options);
    FEAController comparison_controller(make_definition(mesh), options);
    auto *const runtime = &controller.build_assembly().get_runtime();
    auto &assembly = comparison_controller.build_assembly();
    auto *const part = &assembly.get_part("part");
    auto &comparison_material =
        dynamic_cast<LinearElastic &>(dynamic_cast<C3D4 &>(part->get_element("block")).get_material());
    auto *const other = &assembly.get_runtime();
    const auto root = step("preload", .02);
    runtime->apply(nullptr, root, 1.);
    other->apply(nullptr, root, 1.);
    const auto q = runtime->get_initial_gc() + .04;
    TORCH_CHECK(q.numel() == 1);
    const auto full = runtime->assemble_rgc_system(q);
    TORCH_CHECK(full.m_force.numel() == 12);
    check_close(full.m_force, runtime->assemble_rgc_force(q));
    const double h = 1e-5;
    check_close(runtime->assemble_gc_force(q),
                (runtime->total_potential_energy(q + h) - runtime->total_potential_energy(q - h)) / (2 * h));
    const auto system = runtime->assemble_gc_system(q);
    check_close(system.m_values.sum(),
                (runtime->assemble_gc_force(q + h) - runtime->assemble_gc_force(q - h)) / (2 * h));
    controller.get_solver().add_step(root);
    controller.get_solver().add_step(step("close", .04));
    controller.get_solver().add_step(step("release", .01), "preload");
    const auto results = controller.solve();
    for (const auto &r : results)
    {
        TORCH_CHECK(r.m_converged);
    }
    // The same CPU and its indexed alias share one geometry revision across both workers.
    auto threaded_options = options;
    threaded_options.m_worker_devices = {torch::Device("cpu"), torch::Device("cpu:0")};
    StaticImplicitSolver parallel(threaded_options);
    parallel.add_step(root);
    parallel.add_step(step("close", .04));
    parallel.add_step(step("release", .01), "preload");
    parallel.add_step(step("hold", .04), "close");
    const auto revision_before_solve = other->get_revision();
    const auto threaded = parallel.solve(assembly);
    const auto &threaded_runtime = assembly.get_runtime();
    TORCH_CHECK(threaded_runtime.get_revision() == revision_before_solve + 1);
    TORCH_CHECK(&comparison_controller.get_assembly().get_runtime(torch::Device("cpu:0")) == &threaded_runtime);
    TORCH_CHECK(part->get_shared_runtime(torch::kCPU) == threaded_runtime.get_instance("ins").get_part_runtime());
    for (size_t i = 0; i < results.size(); ++i)
    {
        TORCH_CHECK(threaded[i].m_converged);
        check_close(threaded[i].m_gc, results[i].m_gc);
    }
    check_close(threaded.back().m_gc, threaded[1].m_gc);
    auto limited = threaded_options;
    limited.m_maximum_iteration = 1;
    limited.m_maximum_cutbacks = 1;
    StaticImplicitSolver branching(limited);
    branching.add_step(step("root", 0.));
    branching.add_step(step("overload", 100.));
    branching.add_step(step("skipped", 0.), "overload");
    branching.add_step(step("sibling", 0.), "root");
    const auto branches = branching.solve(assembly);
    TORCH_CHECK(branches[0].m_converged && !branches[1].m_converged);
    TORCH_CHECK(!branches[2].m_gc.defined() && branches[3].m_converged);

    TORCH_CHECK(!branching.get_step("overload").m_result.m_converged &&
                branching.get_step("overload").m_result.m_factor == branches[1].m_factor);
    TORCH_CHECK(!branching.get_step("skipped").m_result.m_gc.defined());
    check_close(branching.get_step("sibling").m_result.m_gc, branches[3].m_gc);

    // A fresh assembly prepares the CPU runtime on its first solve.
    const auto cold_def = make_definition(mesh);
    const auto cold = cold_def.create_component();
    TORCH_CHECK(cold);
    StaticImplicitSolver cold_solver(threaded_options);
    cold_solver.add_step(root);
    check_close(cold_solver.solve(*cold).front().m_gc, results.front().m_gc);
    TORCH_CHECK(cold->get_runtime(torch::kCPU).get_revision() == 0);

    StaticImplicitSolver invalid_target(threaded_options);
    invalid_target.add_step(root);
    invalid_target.add_step({"missing-pressure", {}, {}});
    invalid_target.add_step(step("sibling", .01), "preload");
    bool failed = false;
    try
    {
        invalid_target.solve(assembly);
    }
    catch (const c10::Error &)
    {
        failed = true;
    }
    TORCH_CHECK(failed);
    /// Assigns the Young modulus at the solved geometry.
    /// @param[in] p_modulus Material design value.
    const auto set_modulus = [&](const torch::Tensor &p_modulus)
    {
        dynamic_cast<C3D4 &>(controller.get_part("part").get_element("block")).get_material().set_parameters(LinearElasticParameters(p_modulus, scalar(.25)));
        comparison_material.set_parameters(LinearElasticParameters(p_modulus, scalar(.25)));
    };
    /// Sums the independent displacements at equilibrium.
    ///
    /// @param[in] p_gc Reduced displacement vector.
    /// @return Scalar displacement objective.
    const auto displacement = [](const AssemblyRuntime &, const torch::Tensor &p_gc)
    {
        return p_gc.sum();
    };
    std::vector<std::weak_ptr<const Runtime>> gpu_snapshots;
    if (torch::cuda::is_available())
    {
        threaded_options.m_worker_devices = {torch::Device("cuda"), torch::Device("cuda:0")};
        StaticImplicitSolver accelerator(threaded_options);
        accelerator.add_step(root);
        accelerator.add_step(step("close", .04));
        accelerator.add_step(step("release", .01), "preload");
        const auto gpu = accelerator.solve(assembly);
        for (size_t i = 0; i < results.size(); ++i)
        {
            TORCH_CHECK(gpu[i].m_converged && gpu[i].m_gc.is_cpu() && gpu[i].m_execution_device.is_cuda());
            TORCH_CHECK(accelerator.get_step(accelerator.get_step_names()[i]).m_gc.is_cpu());
            check_close(gpu[i].m_gc, results[i].m_gc);
        }
        bool cpu_released = false;
        try
        {
            (void)std::as_const(assembly).get_runtime(torch::kCPU);
        }
        catch (const std::out_of_range &)
        {
            cpu_released = true;
        }
        TORCH_CHECK(cpu_released);
        const auto &cuda_runtime = comparison_controller.get_assembly().get_runtime(torch::Device("cuda"));
        TORCH_CHECK(part->get_shared_runtime(cuda_runtime.get_device()) ==
                    cuda_runtime.get_instance("ins").get_part_runtime());
        const auto gpu_gradient = accelerator.get_sensitivity(assembly, "close", E, set_modulus, displacement);
        TORCH_CHECK(gpu_gradient.is_cpu());
        check_close(gpu_gradient, controller.get_sensitivity("close", E, set_modulus, displacement));

        // Mix CPU and available GPUs in one task pool, then inspect each prepared tree.
        threaded_options.m_worker_devices = {torch::kCPU, torch::Device("cuda:0")};
        if (torch::cuda::device_count() > 1)
        {
            threaded_options.m_worker_devices.emplace_back("cuda:1");
        }
        StaticImplicitSolver mixed(threaded_options);
        mixed.add_step(root);
        mixed.add_step(step("close", .04));
        mixed.add_step(step("release", .01), "preload");
        const auto mixed_results = mixed.solve(assembly);
        for (size_t i = 0; i < results.size(); ++i)
        {
            TORCH_CHECK(mixed_results[i].m_converged);
            check_close(mixed_results[i].m_gc, results[i].m_gc);
        }
        for (const auto device : threaded_options.m_worker_devices)
        {
            const auto &tree = std::as_const(assembly).get_runtime(device);
            TORCH_CHECK(tree.get_device() == device && tree.get_part("part").m_nodes.device() == device);
            TORCH_CHECK(&tree.get_part("part") == tree.get_instance("ins").get_part_runtime().get());
            if (device.is_cuda())
            {
                gpu_snapshots.emplace_back(part->get_shared_runtime(device));
                gpu_snapshots.emplace_back(tree.get_part("part").m_elements_runtime.at("block"));
                gpu_snapshots.emplace_back(comparison_material.get_shared_runtime(device));
                gpu_snapshots.emplace_back(part->get_surfaces("face", device).front());
                gpu_snapshots.emplace_back(assembly.get_instance("ins").get_shared_runtime(device));
            }
        }
    }
    StaticImplicitSolver separate(options);
    separate.add_step(root);
    separate.add_step(step("release", .01));
    check_close(results[2].m_gc, separate.solve(assembly).back().m_gc);
    for (const auto &snapshot : gpu_snapshots)
    {
        TORCH_CHECK(snapshot.expired(), "CPU solve retained a preceding GPU runtime.");
    }
    const auto grad = controller.get_sensitivity("close", E, set_modulus, displacement);
    const auto parallel_results = parallel.solve(assembly);
    TORCH_CHECK(parallel_results[1].m_converged);
    const auto parallel_gradient = parallel.get_sensitivity(assembly, "close", E, set_modulus, displacement);
    check_close(grad, parallel_gradient);
    const auto repeated = controller.get_sensitivity("close", E, set_modulus, displacement);
    check_close(grad, repeated);
    TORCH_CHECK(!grad.requires_grad() && !results[1].m_gc.requires_grad());
    const auto backend = controller.get_solver().get_linear_solver_backend();
    TORCH_CHECK(backend == "pardiso" || backend == "sparselu");
    const auto perturb = [&](const double p_delta)
    {
        comparison_material.set_parameters(LinearElasticParameters(scalar(10. + p_delta), scalar(.25)));
        StaticImplicitSolver independent(options);
        independent.add_step(step("close", .04));
        const auto result = independent.solve(assembly).front();
        TORCH_CHECK(result.m_converged);
        return result.m_gc;
    };
    // Resolve the displacement difference above the Newton stopping error.
    const double design_step = .005;
    const auto plus = perturb(design_step);
    const auto minus = perturb(-design_step);
    check_close(grad, (plus - minus) / (2 * design_step));
    comparison_material.set_parameters(LinearElasticParameters(scalar(10.), scalar(.25)));
    const auto scale = scalar(1.1);
    const auto place = [&](const torch::Tensor &p_scale)
    {
        part->set_parameters(PartParameters(X * torch::stack({p_scale, scalar(1.), scalar(1.)})));
    };
    const auto reaction = [](const AssemblyRuntime &p_runtime, const torch::Tensor &p_gc)
    {
        return p_runtime.assemble_rgc_force(p_gc).reshape({-1, 3})[0][2];
    };
    place(scale);
    StaticImplicitSolver shape_solver(options);
    shape_solver.add_step(root);
    TORCH_CHECK(shape_solver.solve(assembly).front().m_converged);
    const auto shape_grad = shape_solver.get_sensitivity(assembly, "preload", scale, place, reaction);
    const auto shape_value = [&](const double p_delta)
    {
        place(scale.detach() + p_delta);
        const auto result = shape_solver.solve(assembly).front();
        TORCH_CHECK(result.m_converged);
        return reaction(assembly.get_runtime(), result.m_gc);
    };
    const auto high = shape_value(design_step);
    const auto low = shape_value(-design_step);
    TORCH_CHECK(shape_grad.abs().item<double>() > 1e-6);
    check_close(shape_grad, (high - low) / (2 * design_step));
    AssemblyDefinition invalid_definition;
    invalid_definition.m_instances_def.emplace("ins", std::make_shared<InstanceDefinition>("missing"));
    const auto revision = assembly.get_runtime().get_revision();
    bool rejected = false;
    try
    {
        invalid_definition.create_component();
    }
    catch (const std::out_of_range &)
    {
        rejected = true;
    }
    TORCH_CHECK(rejected && assembly.get_runtime().get_revision() == revision);
    auto edited_part = std::make_shared<PartDefinition>(part->get_definition());
    edited_part->m_parameters = part->get_parameters();
    comparison_controller.get_definition().m_parts_def.at("part") = edited_part;
    auto solver = std::make_unique<StaticImplicitSolver>(options);
    solver->add_step(root);
    comparison_controller.set_solver(std::move(solver));
    const auto owned_result = comparison_controller.solve().front();
    TORCH_CHECK(owned_result.m_converged);
    check_close(owned_result.m_gc, shape_solver.get_step("preload").m_gc);
    std::cout << "Static equilibrium, force, tangent, branches and adjoint verified.\n";
}
