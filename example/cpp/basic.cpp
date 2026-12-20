#include <torchfea.hpp>

#include <cstdint>
#include <iostream>

/// Solve a single tetrahedron under a tip moment.
/// @return Zero when the static step converges.
int main()
{
    using namespace torchfea::api;
    const Tensor nodes({0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.}, {4, 3});
    const std::int64_t connectivity[] = {0, 1, 2, 3};
    const std::int64_t base[] = {0, 1, 2};
    const std::int64_t tip[] = {3};
    const std::int64_t fixed[] = {0, 1, 2, 3, 5};

    const auto material = MaterialDefinition::neo_hookean(Tensor::scalar(0.45), Tensor::scalar(4.5));
    PartDefinition part(nodes);
    part.set_element("C3D4", ElementDefinition::c3d4(connectivity, material));
    part.set_node_set("base", base);
    part.set_node_set("tip", tip);

    AssemblyDefinition model;
    model.set_part("tetrahedron", part);
    model.set_instance("body", InstanceDefinition("tetrahedron"));
    model.set_reference_point("rp", ReferencePointDefinition(Tensor({1., 0., 1.}, {3})));
    model.set_constraint("couple", ConstraintDefinition::couple("body", "tip", "rp"));
    model.set_boundary("clamp", BoundaryDefinition::boundary_condition("body", "base", base));
    model.set_boundary("support", BoundaryDefinition::boundary_condition_rp("rp", fixed));
    model.set_load("moment", LoadDefinition::moment("rp"));

    WorkCondition step("bend");
    step.set_load_parameters("moment", LoadParameters::moment(Tensor({0., 0.01, 0.}, {3})));
    FEAController controller(model);
    controller.get_solver().add_step(step);
    controller.initialize();
    controller.solve();

    const auto result = controller.get_solver().get_result("bend");
    if (!result.get_info().m_converged)
    {
        return 1;
    }
    const auto assembly = controller.get_assembly();
    const auto [begin, end] = assembly.get_rgc_slice("rp");
    const auto rotation = assembly.gc_to_rgc(result.get_gc()).select(0, begin + 4);
    std::cout << "Tip rotation about Y = " << rotation.copy_to_cpu().front() << " rad\n";
    return 0;
}
