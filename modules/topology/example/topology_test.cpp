#include "assembly/loads/pressure.h"
#include "controller.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/linear_elastic.h"
#include "topology/fskew_penalty.h"
#include "topology/weighted_material.h"

#include <iostream>

int main()
{
    using namespace torchfea;
    using namespace torchfea::topology;

    const auto nodes = torch::tensor({{0., 0., 0.},
                                      {1., 0., 0.},
                                      {1., 1., 0.},
                                      {0., 1., 0.},
                                      {0., 0., 1.},
                                      {1., 0., 1.},
                                      {1., 1., 1.},
                                      {0., 1., 1.}},
                                     torch::kDouble);
    C3D8Definition block({{0, 1, 2, 3, 4, 5, 6, 7}});
    const LinearElasticDefinition matrix(
        LinearElasticParameters(torch::tensor(10., torch::kDouble), torch::tensor(.3, torch::kDouble)));

    // Material weighting and stabilization can be selected independently.
    const auto rho = torch::linspace(.4, .9, 8, torch::kDouble).reshape({1, 8});
    const auto material_ratio = [](const torch::Tensor &p_rho) { return 1.e-4 + (1. - 1.e-4) * p_rho.pow(3); };
    block.add_material(WeightedMaterialDefinition(matrix, WeightedMaterialParameters(material_ratio(rho))), "matrix");
    block.add_energy(FSkewPenaltyDefinition(FSkewPenaltyParameters(.2 * (1. - rho).square())), "void");

    PartDefinition part{PartParameters(nodes)};
    part.add_element(std::move(block), "body");
    part.add_node_set({0, 1, 2, 3}, "base");
    part.add_surface(SurfaceDefinition({{"body", {0}, 1}}), "top");

    AssemblyDefinition assembly;
    assembly.add_part(std::move(part), "cube");
    assembly.add_instance(InstanceDefinition("cube"), "cube-1");
    assembly.add_boundary(BoundaryConditionDefinition("cube-1", "base"));
    assembly.add_load(PressureDefinition("cube-1", "top"), "pressure");

    FEAController controller(std::move(assembly));
    controller.get_solver().add_step(
        {"press", {{"pressure", std::make_shared<PressureParameters>(torch::tensor(.04, torch::kDouble))}}});
    const auto results = controller.solve();
    // Reapply both fields to the differentiable model created by the sensitivity analyzer.
    const auto apply_design = [material_ratio](Assembly &p_assembly, const torch::Tensor &p_rho)
    {
        auto &solid = dynamic_cast<C3D8 &>(p_assembly.get_part("cube").get_element("body"));
        solid.get_material("matrix").set_parameters(WeightedMaterialParameters(material_ratio(p_rho)));
        solid.get_energy("void").set_parameters(FSkewPenaltyParameters(.2 * (1. - p_rho).square()));
    };
    const auto objective = [](const auto &p_states) { return p_states.at("press").m_gc.norm(); };
    const auto gradient =
        controller.get_sensitivity_analyzer().get_sensitivity({"press"}, rho, apply_design, objective);

    controller.get_assembly().prepare();
    const auto &body = dynamic_cast<const C3D8 &>(controller.get_assembly().get_part("cube").get_element("body"));
    const auto &material = dynamic_cast<const WeightedMaterial &>(body.get_material("matrix"));
    std::cout << "Volume fraction = " << material.get_volume_fraction(rho)
              << "\nDisplacement norm = " << results.front().m_gc.norm() << '\n';

    std::cout << "Displacement norm gradient by integration point\n" << gradient << '\n';
}
