#include "controller.h"
#include "model/elements/dimension3/c3d4.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/loads/pressure.h"
#include <iostream>

#include <utility>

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
}  // namespace
/// Runs the pressure model and its configured numerical checks.
///
/// @return Zero when the calculation succeeds.
int main()
{
    using namespace torchfea;
    const auto E = scalar(10.);
    const auto material =
        std::make_shared<LinearElastic>(LinearElasticDefinition{}, LinearElasticParameters(E, scalar(.25)));
    PartDefinition mesh;
    mesh.m_elements.emplace("block", std::make_shared<C3D4>(ElementDefinition(
                                         torch::tensor({{0, 1, 2, 3}}, torch::kLong), material)));
    mesh.m_node_sets.emplace("base", torch::tensor({0, 1, 2}, torch::kLong));
    mesh.m_node_sets.emplace("tip", torch::tensor({3}, torch::kLong));
    mesh.m_surfaces.emplace("face", torch::tensor({{1, 2, 3}}, torch::kLong));
    auto X = torch::eye(3, torch::kDouble);
    X = torch::cat({torch::zeros({1, 3}, X.options()), X});
    const auto part = std::make_shared<Part>(mesh, PartParameters(X));
    AssemblyDefinition def;
    def.m_instances.emplace("ins", std::pair{std::make_unique<InstanceDefinition>("part"),
                                             std::make_unique<InstanceParameters>()});
    def.m_boundaries.emplace("base", std::pair{std::make_unique<BoundaryConditionDefinition>(
                                                   "ins", "base", std::vector<int64_t>{0, 1, 2}),
                                               std::make_unique<EmptyParameters>()});
    def.m_boundaries.emplace("guide", std::pair{std::make_unique<BoundaryConditionDefinition>(
                                                    "ins", "tip", std::vector<int64_t>{0, 1}),
                                                std::make_unique<EmptyParameters>()});
    def.m_loads.emplace("p", std::make_unique<PressureDefinition>("ins", "face"));
    FEAController controller(std::move(def), {{"part", part}});
    controller.get_solver().add_step(step("preload", .02));
    const auto result = controller.solve().front();
    std::cout << "Tip z displacement = " << result.m_gc.item<double>() << '\n';
    return result.m_converged ? 0 : 1;
}
