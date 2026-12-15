#include "assembly/loads/pressure.h"
#include "controller.h"
#include "sensitivity/sensitivity_analyzer.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/linear_elastic.h"
#include "topology/fskew_penalty.h"
#include "topology/weighted_material.h"

#include <torch/cuda.h>

#include <iostream>

namespace
{
    using namespace torchfea;
    using namespace torchfea::topology;

    torch::Tensor scalar(const double p_x)
    {
        return torch::tensor(p_x, torch::kDouble);
    }

    void check(const torch::Device p_device, const bool p_weight, const bool p_stabilize)
    {
        const auto nodes = torch::tensor({{0., 0., 0.},
                                          {1., 0., 0.},
                                          {1., 1., 0.},
                                          {0., 1., 0.},
                                          {0., 0., 1.},
                                          {1., 0., 1.},
                                          {1., 1., 1.},
                                          {0., 1., 1.}},
                                         torch::kDouble);
        const auto field = torch::linspace(.42, .84, 8, torch::kDouble).reshape({1, 8});
        const LinearElasticDefinition law(LinearElasticParameters(scalar(10.), scalar(.3)));

        /// Applies the design-dependent inputs to one definition for either solving or differentiation.
        /// @param[in,out] p_definition Target definition.
        /// @param[in] p_design Integration-point density values.
        const auto apply = [&](AssemblyDefinition &p_definition, const torch::Tensor &p_design)
        {
            C3D8Definition block({{0, 1, 2, 3, 4, 5, 6, 7}});
            if (p_weight)
            {
                const auto ratio = .01 + .99 * p_design / (1. + 2. * (1. - p_design));
                block.add_material(WeightedMaterialDefinition(law, WeightedMaterialParameters(ratio)), "law");
            }
            else
            {
                block.add_material(law, "law");
            }
            if (p_stabilize)
            {
                block.add_energy(FSkewPenaltyDefinition(FSkewPenaltyParameters(.2 * (1. - p_design).square())), "void");
            }
            auto part = std::make_shared<PartDefinition>(PartParameters(nodes));
            part->add_element(std::move(block), "block");
            part->add_node_set({0, 1, 2, 3}, "base");
            part->add_surface(SurfaceDefinition({{"block", {0}, 1}}), "top");
            p_definition.set_part(std::move(part), "part");
        };
        AssemblyDefinition definition;
        apply(definition, field);
        for (const std::string name : {"left", "right"})
        {
            const auto shift = torch::tensor({name == "left" ? 0. : 2., 0., 0.}, torch::kDouble);
            definition.add_instance(InstanceDefinition("part", InstanceParameters(shift)), name);
            definition.add_boundary(BoundaryConditionDefinition(name, "base"));
            definition.add_load(PressureDefinition(name, "top"), name);
        }

        StaticOptions options;
        options.m_tolerance = 1.e-11;
        options.m_worker_devices = {p_device, p_device};
        FEAController controller(std::move(definition), options);
        auto &solver = controller.get_solver();
        for (const std::string name : {"a", "b"})
        {
            const double p = name == "a" ? .04 : .08;
            solver.add_step({name,
                             {{"left", std::make_shared<PressureParameters>(scalar(p))},
                              {"right", std::make_shared<PressureParameters>(scalar(p * .7))}}});
        }
        if (p_device.is_cpu() && p_weight && p_stabilize)
        {
            controller.save_model("topology.tfea");
            const auto restored = FEAController::load_model("topology.tfea");
            TORCH_CHECK(restored && restored->get_solver().get_step_names() == solver.get_step_names());
            const auto expected = controller.solve();
            const auto actual = restored->solve();
            TORCH_CHECK(expected.size() == 2 && actual.size() == expected.size());
            for (size_t i = 0; i < expected.size(); ++i)
            {
                TORCH_CHECK(expected[i].m_converged && actual[i].m_converged);
                TORCH_CHECK(torch::allclose(expected[i].m_gc, actual[i].m_gc, 1.e-10, 1.e-12));
            }
        }
        /// @param[in] p_design Perturbed integration-point densities.
        /// @return Sum of squared displacements from the current design's equilibria.
        const auto solve = [&](const torch::Tensor &p_design)
        {
            apply(controller.get_definition(), p_design);
            controller.initialize();
            const auto steps = controller.solve();
            TORCH_CHECK(steps[0].m_converged && steps[1].m_converged);
            return steps[0].m_gc.square().sum() + steps[1].m_gc.square().sum();
        };

        /// @return Analyzer bound to the most recently solved model and its equilibria.
        const auto analyze = [&]
        { return StaticSensitivityAnalyzer(controller.get_definition(), solver.get_results()); };
        const auto &x = field;
        const auto direction = torch::linspace(.2, 1., 8, x.options()).reshape_as(x);
        solve(x);
        const auto analyzer = analyze();
        const auto grad = analyzer.get_sensitivity(
            {"a", "b"}, x, apply, [](const auto &p_states)
            { return p_states.at("a").m_gc.square().sum() + p_states.at("b").m_gc.square().sum(); });
        const auto derivative = (grad * direction).sum();
        TORCH_CHECK(derivative.abs().item<double>() > 1.e-9);
        torch::Tensor jacobian_derivative;
        if (p_weight && p_stabilize)
        {
            const auto jacobian_grad =
                analyzer.get_jacobian_sensitivity({"a"}, {"left"}, x, apply, [](const auto &p_states)
                                                  { return p_states.at("a").m_jacobian.at("left").square().sum(); });
            jacobian_derivative = (jacobian_grad * direction).sum();
        }
        for (const double h : {1.e-4, 3.e-5})
        {
            const auto plus = solve(x + h * direction);
            torch::Tensor jacobian_plus;
            if (jacobian_derivative.defined())
            {
                jacobian_plus = analyze().get_jacobian({"a"}, {"left"}).at("a").at("left").square().sum();
            }
            const auto minus = solve(x - h * direction);
            const auto difference = (plus - minus) / (2. * h);
            std::cout << p_device << " field=" << p_weight << " FSkew=" << p_stabilize << " h=" << h
                      << " adjoint=" << derivative.item<double>() << " FD=" << difference.item<double>() << std::endl;
            TORCH_CHECK(torch::allclose(derivative, difference, 2.e-5, 1.e-10));
            if (jacobian_derivative.defined())
            {
                const auto jacobian_minus = analyze().get_jacobian({"a"}, {"left"}).at("a").at("left").square().sum();
                const auto diff = (jacobian_plus - jacobian_minus) / (2. * h);
                TORCH_CHECK(torch::allclose(jacobian_derivative, diff, 2.e-5, 1.e-9), jacobian_derivative, diff);
            }
        }
    }
}

int main()
{
    check(torch::kCPU, true, false);
    check(torch::kCPU, false, true);
    check(torch::kCPU, true, true);
    if (torch::cuda::is_available())
    {
        check(torch::Device(torch::kCUDA, 0), true, true);
    }
}
