#include "solver/static/solver.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/loads/pressure.h"
#include <iostream>

namespace
{
    using namespace torchfea;
    torch::Tensor scalar(const double p_x)
    {
        return torch::tensor(p_x, torch::kDouble);
    }
    WorkCondition step(const std::string &p_name, const double p_pressure)
    {
        return {p_name, {{"p", std::make_shared<PressureParameters>(scalar(p_pressure))}}, {}};
    }
    void check_close(const torch::Tensor &p_x, const torch::Tensor &p_y)
    {
        TORCH_CHECK(torch::allclose(p_x, p_y, 1e-6, 1e-9), "Mismatch ", p_x, " vs ", p_y);
    }
}  // namespace
int main()
{
    using namespace torchfea;
    const auto E = scalar(10.).requires_grad_(true);
    auto material =
        std::make_shared<LinearElastic>(LinearElasticDefinition{}, LinearElasticParameters(E, scalar(.25)));
    PartDefinition mesh;
    mesh.m_elements.emplace(
        "block",
        std::make_shared<C3D4>(ElementDefinition(torch::tensor({{0, 1, 2, 3}}, torch::kLong), material)));
    mesh.m_node_sets.emplace("base", torch::tensor({0, 1, 2}, torch::kLong));
    mesh.m_node_sets.emplace("tip", torch::tensor({3}, torch::kLong));
    mesh.m_surfaces.emplace("face", torch::tensor({{1, 2, 3}}, torch::kLong));
    auto X = torch::eye(3, torch::kDouble);
    X = torch::cat({torch::zeros({1, 3}, X.options()), X});
    const auto part = std::make_shared<Part>(mesh, PartParameters(X));
    AssemblyDefinition def;
    def.m_instances.emplace("ins", std::pair{InstanceDefinition("part"), InstanceParameters{}});
    def.m_boundaries.emplace(
        "base", std::make_shared<BoundaryConditionDefinition>("ins", "base", std::vector<int64_t>{0, 1, 2}));
    def.m_boundaries.emplace(
        "guide", std::make_shared<BoundaryConditionDefinition>("ins", "tip", std::vector<int64_t>{0, 1}));
    def.m_loads.emplace("p", std::make_shared<PressureDefinition>("ins", "face"));
    const auto assembly = std::make_shared<Assembly>(def);
    const auto runtime = assembly->build_assembler({{"part", part}});
    auto other = assembly->build_assembler({{"part", part}});
    const auto root = step("preload", .02);
    runtime->apply(nullptr, root, 1.);
    other->apply(nullptr, root, 1.);
    const auto q = runtime->initial_gc() + .04;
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
    StaticOptions options;
    options.m_tolerance = 1e-12;
    options.m_initial_increment = .5;
    StaticImplicitSolver solver(options);
    solver.add_step(root);
    solver.add_step(step("close", .04));
    solver.add_step(step("release", .01), "preload");
    auto results = solver.solve(*runtime);
    for (const auto &r : results)
        TORCH_CHECK(r.m_converged);
    StaticImplicitSolver separate(options);
    separate.add_step(root);
    separate.add_step(step("release", .01));
    check_close(results[2].m_gc, separate.solve(*other).back().m_gc);
    const auto grad = solver.get_sensitivity(*runtime,
                                             "close",
                                             E,
                                             [](const Assembler &, const torch::Tensor &p_gc)
                                             {
                                                 return p_gc.sum();
                                             });
    const auto perturb = [&](const double p_delta)
    {
        material->set_parameters(LinearElasticParameters(scalar(10. + p_delta), scalar(.25)));
        other->update();
        StaticImplicitSolver independent(options);
        independent.add_step(step("close", .04));
        const auto result = independent.solve(*other).front();
        TORCH_CHECK(result.m_converged);
        return result.m_gc;
    };
    const auto plus = perturb(h), minus = perturb(-h);
    check_close(grad, (plus - minus) / (2 * h));
    material->set_parameters(LinearElasticParameters(scalar(10.), scalar(.25)));
    const auto scale = scalar(1.1).requires_grad_(true);
    const auto place = [&](const torch::Tensor &p_scale)
    {
        part->set_parameters(PartParameters(X * torch::stack({p_scale, scalar(1.), scalar(1.)})));
        other->update();
    };
    const auto reaction = [](const Assembler &p_runtime, const torch::Tensor &p_gc)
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
    const auto high = shape_value(h), low = shape_value(-h);
    TORCH_CHECK(shape_grad.abs().item<double>() > 1e-6);
    check_close(shape_grad, (high - low) / (2 * h));
    std::cout << "Static equilibrium, force, tangent, branches and adjoint verified.\n";
}
