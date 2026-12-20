#include <torchfea/sensitivity.hpp>

#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

/// Differentiate a one-DOF tetrahedron and test exception propagation at both callback boundaries.
/// @return Zero if displacement and Jacobian derivatives use the design leaf.
int main()
{
    using namespace torchfea::api;
    if (!StaticSensitivityAnalyzer::is_available())
    {
        return 0;
    }

    const Tensor nodes({0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.}, {4, 3});
    const std::int64_t connectivity[] = {0, 1, 2, 3};
    const std::int64_t base[] = {0, 1, 2};
    const std::int64_t tip[] = {3};
    const std::int64_t fixed[] = {0, 1, 2, 3, 5};
    const auto material = MaterialDefinition::neo_hookean(Tensor::scalar(0.45), Tensor::scalar(4.5));
    PartDefinition part(nodes, 1);
    part.set_element("C3D4", ElementDefinition::c3d4(connectivity, material));
    part.set_node_set("base", base);
    part.set_node_set("tip", tip);

    AssemblyDefinition model;
    model.set_part("P", part);
    model.set_instance("I", InstanceDefinition("P"));
    model.set_reference_point("rp", ReferencePointDefinition(Tensor({1., 0., 1.}, {3})));
    model.set_constraint("tie", ConstraintDefinition::couple("I", "tip", "rp"));
    model.set_boundary("base", BoundaryDefinition::boundary_condition("I", "base", base));
    model.set_boundary("support", BoundaryDefinition::boundary_condition_rp("rp", fixed));
    model.set_load("M", LoadDefinition::moment("rp"));

    FEAController controller(model);
    WorkCondition step("step");
    step.set_load_parameters("M", LoadParameters::moment(Tensor({0., 0.01, 0.}, {3})));
    auto solver = controller.get_solver();
    solver.add_step(step);
    controller.initialize();
    controller.solve();

    StaticSensitivityAnalyzer analyzer(controller.get_definition());
    analyzer.add_result(solver.get_result("step"));
    const auto single = analyzer.get_jacobian("step", "M").copy_to_cpu();
    const auto block = analyzer.get_jacobians({"step"}).get_block("step", "M").copy_to_cpu();
    if (single.size() != 3 || !(std::abs(single[1]) > 0.) || block.size() != 3 ||
        !(std::abs(block[1] - single[1]) < 1e-10))
    {
        throw std::runtime_error("Unexpected rotation Jacobian");
    }

    // The C adapter must return before rethrowing the original C++ exception.
    struct Failure
    {
        bool m_during_apply;
    };
    for (const bool reject_design : {true, false})
    {
        try
        {
            (void)analyzer.get_sensitivity(
                {"step"}, nodes,
                [reject_design](AssemblyDefinition &, const Tensor &)
                {
                    if (reject_design)
                    {
                        throw Failure{true};
                    }
                },
                [](std::span<const StaticSensitivityState>) -> Tensor { throw Failure{false}; });
            throw std::runtime_error("Callback failure was swallowed");
        }
        catch (const Failure &failure)
        {
            if (failure.m_during_apply != reject_design)
            {
                throw std::runtime_error("Wrong callback exception");
            }
        }
    }

    const auto bind = [](AssemblyDefinition &p_model, const Tensor &p_leaf)
    { p_model.set_part_parameters("P", p_leaf); };
    const auto gradient =
        analyzer.get_sensitivity({"step"}, nodes, bind,
                                 [](std::span<const StaticSensitivityState> p_states)
                                 {
                                     if (p_states.size() != 1 || p_states.front().apply().get_num_gc_dofs() != 1)
                                     {
                                         throw std::runtime_error("Unexpected equilibrium state");
                                     }
                                     return p_states.front().get_gc().sum();
                                 });
    if (gradient.numel() != 12 || !(std::abs(gradient.copy_to_cpu().back()) > 1e-12))
    {
        throw std::runtime_error("Expected a nonzero displacement derivative");
    }

    // Column 1 of the full moment Jacobian becomes column 0 of the compact block.
    const auto full =
        analyzer.get_jacobian_sensitivity({"step"}, {"M"}, nodes, bind, [](auto p_states)
                                          { return p_states.front().get_jacobian("M").select(1, 1).square().sum(); });
    const auto compact = analyzer.get_jacobian_column_sensitivity(
        {"step"}, {{"step", "M", 1}}, nodes, bind,
        [](auto p_states) { return p_states.front().get_jacobian("M").select(1, 0).square().sum(); });
    const auto expected = full.copy_to_cpu().back();
    if (!(std::abs(expected) > 1e-12) || !(std::abs(compact.copy_to_cpu().back() - expected) < 1e-9))
    {
        throw std::runtime_error("Jacobian column selection changed the derivative");
    }
}
