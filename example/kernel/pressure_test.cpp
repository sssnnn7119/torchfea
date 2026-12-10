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
}  // namespace
int main()
{
    using namespace torchfea;
    const auto E = scalar(10.);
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
    StaticImplicitSolver solver;
    solver.add_step(step("preload", .02));
    const auto result = solver.solve(*runtime).front();
    std::cout << "Tip z displacement = " << result.m_gc.item<double>() << '\n';
    return result.m_converged ? 0 : 1;
}
