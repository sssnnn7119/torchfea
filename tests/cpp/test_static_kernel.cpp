#include "controller.h"
#include "solver/static/solver.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/materials/linear_elastic.h"
#include "assembly/loads/pressure.h"
#include <c10/util/Exception.h>

#include <iostream>

#include <cstdint>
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
    AssemblyDefinition make_definition(const std::shared_ptr<Part> &p_part)
    {
        AssemblyDefinition definition;
        definition.m_instances.emplace("ins", std::pair{std::make_unique<InstanceDefinition>(p_part),
                                                        std::make_unique<InstanceParameters>()});
        definition.m_boundaries.emplace("base", std::pair{std::make_unique<BoundaryConditionDefinition>(
                                                              "ins", "base", std::vector<int64_t>{0, 1, 2}),
                                                          std::make_unique<EmptyParameters>()});
        definition.m_boundaries.emplace("guide", std::pair{std::make_unique<BoundaryConditionDefinition>(
                                                               "ins", "tip", std::vector<int64_t>{0, 1}),
                                                           std::make_unique<EmptyParameters>()});
        definition.m_loads.emplace("p", std::make_unique<PressureDefinition>("ins", "face"));
        return definition;
    }
}  // namespace
/// Runs the pressure model and its configured numerical checks.
///
/// @return Zero when the calculation succeeds.
int main()
{
    using namespace torchfea;
    const auto E = scalar(10.).requires_grad_(true);
    const auto material =
        std::make_shared<LinearElastic>(LinearElasticDefinition{}, LinearElasticParameters(E, scalar(.25)));
    PartDefinition mesh;
    mesh.m_elements.emplace("block",
                            std::make_unique<C3D4>(ElementDefinition({0}, {{0, 1, 2, 3}}, material)));
    mesh.m_node_sets.emplace("base", std::vector<int64_t>{0, 1, 2});
    mesh.m_node_sets.emplace("tip", std::vector<int64_t>{3});
    mesh.m_surfaces.emplace("face", std::vector<std::pair<std::vector<int64_t>, int64_t>>{{{0}, 2}});
    auto X = torch::eye(3, torch::kDouble);
    X = torch::cat({torch::zeros({1, 3}, X.options()), X});
    const auto part = std::make_shared<Part>(std::move(mesh), PartParameters(X));
    StaticOptions options;
    options.m_tolerance = 1e-12;
    options.m_initial_increment = .5;
    FEAController controller(make_definition(part), {{"part", part}}, options);
    FEAController comparison_controller(make_definition(part), {{"part", part}}, options);
    auto *const runtime = &controller.get_assembly().get_runtime();
    auto *const other = &comparison_controller.get_assembly().get_runtime();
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
    StaticImplicitSolver separate(options);
    separate.add_step(root);
    separate.add_step(step("release", .01));
    check_close(results[2].m_gc, separate.solve(*other).back().m_gc);
    const auto grad = controller.get_sensitivity("close", E,
                                                 [](const AssemblyRuntime &, const torch::Tensor &p_gc)
                                                 {
                                                     return p_gc.sum();
                                                 });
    const auto perturb = [&](const double p_delta)
    {
        material->set_parameters(LinearElasticParameters(scalar(10. + p_delta), scalar(.25)));
        comparison_controller.get_assembly().update();
        StaticImplicitSolver independent(options);
        independent.add_step(step("close", .04));
        const auto result = independent.solve(*other).front();
        TORCH_CHECK(result.m_converged);
        return result.m_gc;
    };
    const auto plus = perturb(h);
    const auto minus = perturb(-h);
    check_close(grad, (plus - minus) / (2 * h));
    material->set_parameters(LinearElasticParameters(scalar(10.), scalar(.25)));
    const auto scale = scalar(1.1).requires_grad_(true);
    const auto place = [&](const torch::Tensor &p_scale)
    {
        part->set_parameters(PartParameters(X * torch::stack({p_scale, scalar(1.), scalar(1.)})));
        comparison_controller.get_assembly().update();
    };
    const auto reaction = [](const AssemblyRuntime &p_runtime, const torch::Tensor &p_gc)
    {
        return p_runtime.assemble_rgc_force(p_gc).reshape({-1, 3})[0][2];
    };
    place(scale);
    StaticImplicitSolver shape_solver(options);
    shape_solver.add_step(root);
    TORCH_CHECK(shape_solver.solve(*other).front().m_converged);
    const auto shape_grad = shape_solver.get_sensitivity(*other, "preload", scale, reaction);
    const auto shape_value = [&](const double p_delta)
    {
        place(scale.detach() + p_delta);
        const auto result = shape_solver.solve(*other).front();
        TORCH_CHECK(result.m_converged);
        return reaction(*other, result.m_gc);
    };
    const auto high = shape_value(h);
    const auto low = shape_value(-h);
    TORCH_CHECK(shape_grad.abs().item<double>() > 1e-6);
    check_close(shape_grad, (high - low) / (2 * h));
    comparison_controller.set_solver(std::make_unique<StaticImplicitSolver>(options));
    comparison_controller.get_solver().add_step(root);
    const auto owned_result = comparison_controller.solve().front();
    TORCH_CHECK(owned_result.m_converged);
    check_close(owned_result.m_gc, shape_solver.get_step("preload").m_gc);
    AssemblyDefinition invalid_definition;
    invalid_definition.m_instances.emplace(
        "ins", std::pair{std::make_unique<InstanceDefinition>(part), std::make_unique<InstanceParameters>()});
    invalid_definition.m_boundaries.emplace(
        "base",
        std::pair{std::make_unique<BoundaryConditionDefinition>("ins", "base", std::vector<int64_t>{0, 1, 2}),
                  std::make_unique<PressureParameters>(scalar(.02))});
    comparison_controller.get_assembly().set_definition(std::move(invalid_definition));
    const auto revision = other->get_revision();
    bool rejected = false;
    try
    {
        comparison_controller.get_assembly().update();
    }
    catch (const c10::Error &)
    {
        rejected = true;
    }
    TORCH_CHECK(rejected && other->get_revision() == revision);
    std::cout << "Static equilibrium, force, tangent, branches and adjoint verified.\n";
}
