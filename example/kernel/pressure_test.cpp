#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "controller.h"
#include "inp/inp.h"
#include "logging.h"
#include "output.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/materials/neo_hookean.h"
#ifdef TORCHFEA_ENABLE_SENSITIVITY
#include "sensitivity/sensitivity_analyzer.h"
#endif
#include "solver/sparse_solver.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <utility>

/// Differentiates the change in RP1 rotation between two pressures with respect to geometry and material.
///
/// @param[in] p_argc Number of command-line arguments including the executable name.
/// @param[in] p_argv Optional input INP, output directory and device for workers 3 and 4, in that order.
/// @return EXIT_SUCCESS after convergence and CSV export, otherwise EXIT_FAILURE.
int main(const int p_argc, char **p_argv)
{
    using namespace torchfea;
    try
    {
        const std::filesystem::path input = p_argc > 1 ? p_argv[1] : "example/models/pressure_c3d4.inp";
        const std::filesystem::path output = p_argc > 2 ? p_argv[2] : "build/example/output/pressure_test";
        const torch::Device device(p_argc > 3 ? p_argv[3] : "cuda");
        std::filesystem::create_directories(output);
        enable_logging(LogLevel::debug, output / "pressure_test.log", LogLevel::debug);
        std::cout << "Reading " << input << std::endl;
        AssemblyDefinition assembly;
        assembly.add_part(inp::FeaInp::from_inp(input).to_part("final_model"), "final_model");
        assembly.add_instance(InstanceDefinition("final_model"), "final_model-1");
        assembly.add_reference_point(
            ReferencePointDefinition(ReferencePointParameters(torch::tensor({0., 0., 80.}, torch::kDouble))), "RP1");
        assembly.add_constraint(CoupleDefinition("final_model-1", "surface_0_Head", "RP1"), "head");
        assembly.add_boundary(BoundaryConditionDefinition("final_model-1", "surface_0_Bottom"), "fixed");
        assembly.add_load(PressureDefinition("final_model-1", "surface_1_All"), "pressure");

        StaticOptions options;
        options.m_tolerance = 1e-8;
        options.m_worker_devices = {torch::kCPU, torch::kCPU, device, device};
        FEAController controller(std::move(assembly), options);
        auto &solver = controller.get_solver();
        for (int route = 1; route <= 4; ++route)
        {
            const auto prefix = "route_" + std::to_string(route);
            const auto root = prefix + "_0.04kPa";
            solver.add_step(
                {root, {{"pressure", std::make_shared<PressureParameters>(torch::tensor(.04, torch::kDouble))}}});
            solver.add_step({prefix + "_0.06kPa",
                             {{"pressure", std::make_shared<PressureParameters>(torch::tensor(.06, torch::kDouble))}}},
                            root);
        }
        controller.save_model(output / "pressure.tfea");
        const auto &definition = controller.get_definition();
        const auto &part = *definition.get_parts().at("final_model");
        const auto &nodes = part.m_parameters.m_nodes;
        std::cout << "Nodes: " << nodes.size(0) << "; workers: cpu, cpu, " << device << ", " << device << std::endl;
        std::cout << SparseSolver::pardiso_diagnostic() << std::endl;
        std::cout << "Solving pressure equilibrium..." << std::endl;
        controller.solve();

        // Both equilibria of the first route contribute to the rotation increment.
        const std::string preload_step = "route_1_0.04kPa";
        const std::string output_step = "route_1_0.06kPa";
        const auto &preload = solver.get_result(preload_step);
        const auto &result = solver.get_result(output_step);
        if (!preload.m_converged || !result.m_converged)
        {
            std::cerr << (preload.m_converged ? output_step : preload_step) << " did not converge" << std::endl;
            return EXIT_FAILURE;
        }
        preload.save(output / "pressure_preload.tres");
        result.save(output / "pressure.tres");
        const auto &model = controller.get_assembly();
        std::cout << "Independent coordinates: " << result.m_gc.numel() << std::endl;
        example::write_displacements(output / "pressure_displacements.csv", model, model.gc_to_rgc(result.m_gc),
                                     {"final_model-1"});

#ifdef TORCHFEA_ENABLE_SENSITIVITY
        const auto &block = *part.get_elements().at("C3D4");
        const auto &material = dynamic_cast<const NeoHookeanDefinition &>(*block.get_materials().at("material_0"));
        const auto &parameters = material.m_parameters;
        const auto moduli = torch::stack({parameters.m_mu, parameters.m_kappa});
        const auto design = torch::cat({nodes.flatten(), moduli});

        /// Connects the original C3D4 mesh and its uniform material to the same design graph.
        ///
        /// @param[in,out] p_definition Temporary definition shared by both analysis steps.
        /// @param[in] p_design Flattened node coordinates followed by the shear and bulk moduli.
        const auto apply_design = [](AssemblyDefinition &p_definition, const torch::Tensor &p_design)
        {
            auto mesh = std::make_shared<PartDefinition>(*p_definition.get_parts().at("final_model"));
            const auto &connectivity = mesh->get_elements().at("C3D4")->m_elems;
            mesh->m_parameters = PartParameters(p_design.slice(0, 0, -2).reshape({-1, 3}));
            const auto law = std::make_shared<NeoHookeanDefinition>(NeoHookeanParameters(p_design[-2], p_design[-1]));
            mesh->set_element(std::make_shared<C3D4Definition>(connectivity, law), "C3D4");
            p_definition.set_part(std::move(mesh), "final_model");
        };

        /// @param[in] p_state Converged pressure step on the shared analysis assembly.
        /// @return RP1 rotation about the y axis in radians.
        const auto rotation = [](const StaticSensitivityState &p_state)
        {
            const auto &assembly = p_state.apply();
            const auto begin = assembly.get_rgc_slice("RP1").first;
            return assembly.gc_to_rgc(p_state.m_gc).select(0, begin + 4);
        };
        /// @param[in] p_states Equilibria along the first pressure route.
        /// @return Differentiable rotation increment from 0.04 to 0.06 kPa.
        const auto objective = [&](const std::map<std::string, StaticSensitivityState> &p_states)
        {
            const auto initial = rotation(p_states.at(preload_step));
            const auto final = rotation(p_states.at(output_step));
            const auto increment = final - initial;
            std::cout << std::setprecision(12) << "RP1 Ry at 0.04 kPa: " << initial.item<double>() << " rad\n"
                      << "RP1 Ry at 0.06 kPa: " << final.item<double>() << " rad\n"
                      << "J = Ry(0.06) - Ry(0.04): " << increment.item<double>() << " rad" << std::endl;
            return increment;
        };

        const StaticSensitivityAnalyzer analyzer(definition, {preload, result});
        const auto gradient = analyzer.get_sensitivity({preload_step, output_step}, design, apply_design, objective);
        const auto node_gradient = gradient.slice(0, 0, -2).reshape_as(nodes);
        const auto material_gradient = gradient.slice(0, -2);
        example::write_sensitivity(output / "pressure_sensitivity.csv", "final_model", nodes, node_gradient);
        example::write_material_sensitivity(output / "pressure_material_sensitivity.csv", "final_model", "C3D4",
                                            "material_0", moduli, material_gradient);
        std::cout << "dJ/dmu = " << material_gradient[0].item<double>()
                  << ", dJ/dkappa = " << material_gradient[1].item<double>() << '\n';
        std::cout << "Saved displacements and sensitivities to " << output << std::endl;
#else
        std::cout << "Saved displacements to " << output << std::endl;
#endif
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
