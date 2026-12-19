#include "assembly/loads/pressure.h"
#include "controller.h"
#ifdef TORCHFEA_ENABLE_SENSITIVITY
#include "sensitivity/sensitivity_analyzer.h"
#endif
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
    const auto rho = torch::linspace(.4, .9, 8, torch::kDouble).reshape({1, 8});

    /// Maps the integration-point densities to material and stabilization inputs for both analyses.
    /// @param[in,out] p_definition Model receiving the cube definition.
    /// @param[in] p_rho Densities at the eight integration points.
    const auto apply_design = [&](AssemblyDefinition &p_definition, const torch::Tensor &p_rho)
    {
        const auto ratio = 1.e-4 + (1. - 1.e-4) * p_rho.pow(3);
        const LinearElasticDefinition matrix(
            LinearElasticParameters(torch::tensor(10., torch::kDouble), torch::tensor(.3, torch::kDouble)));
        C3D8Definition block({{0, 1, 2, 3, 4, 5, 6, 7}});
        block.add_material(WeightedMaterialDefinition(matrix, WeightedMaterialParameters(ratio)), "matrix");
        block.add_energy(FSkewPenaltyDefinition(FSkewPenaltyParameters(.2 * (1. - p_rho).square())), "void");

        auto part = std::make_shared<PartDefinition>(PartParameters(nodes));
        part->add_element(std::move(block), "body");
        part->add_node_set({0, 1, 2, 3}, "base");
        part->add_surface(SurfaceDefinition({{"body", {0}, 1}}), "top");
        p_definition.set_part(std::move(part), "cube");
    };

    AssemblyDefinition assembly;
    apply_design(assembly, rho);
    assembly.add_instance(InstanceDefinition("cube"), "cube-1");
    assembly.add_boundary(BoundaryConditionDefinition("cube-1", "base"));
    assembly.add_load(PressureDefinition("cube-1", "top"), "pressure");

    FEAController controller(std::move(assembly));
    controller.get_solver().add_step(
        {"press", {{"pressure", std::make_shared<PressureParameters>(torch::tensor(.04, torch::kDouble))}}});
    const auto results = controller.solve();
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    const StaticSensitivityAnalyzer analyzer(controller.get_definition(), results);
    const auto gradient = analyzer.get_sensitivity({"press"}, rho, apply_design, [](const auto &p_states)
                                                   { return p_states.at("press").m_gc.norm(); });
#endif

    controller.get_assembly().prepare();
    const auto &body = dynamic_cast<const C3D8 &>(controller.get_assembly().get_part("cube").get_element("body"));
    const auto &material = dynamic_cast<const WeightedMaterial &>(body.get_material("matrix"));
    std::cout << "Volume fraction = " << material.get_volume_fraction(rho)
              << "\nDisplacement norm = " << results.front().m_gc.norm() << '\n';

#ifdef TORCHFEA_ENABLE_SENSITIVITY
    std::cout << "Displacement norm gradient by integration point\n" << gradient << '\n';
#endif
}
