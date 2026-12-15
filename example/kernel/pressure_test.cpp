#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "controller.h"
#include "sensitivity/sensitivity_analyzer.h"
#include "inp/inp.h"
#include "logging.h"
#include "output.h"
#include "solver/sparse_solver.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

/// Solves the original single-part C3D4 pressure model and its full coordinate sensitivity.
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
        std::cout << "Nodes: "
                  << controller.get_definition().get_parts().at("final_model")->m_parameters.m_nodes.size(0)
                  << "; workers: cpu, cpu, " << device << ", " << device << std::endl;
        std::cout << SparseSolver::pardiso_diagnostic() << std::endl;
        std::cout << "Solving pressure equilibrium..." << std::endl;
        controller.solve();
        // Export the final equilibrium of the first route.
        const std::string output_step = "route_1_0.06kPa";
        const auto &result = solver.get_result(output_step);
        result.save(output / "pressure.tres");
        std::cout << "Converged: " << (result.m_converged ? "yes" : "no") << "; load factor: " << result.m_factor
                  << std::endl;
        if (!result.m_converged)
        {
            return EXIT_FAILURE;
        }

        /// Reads the physical y rotation independently of reduced-coordinate ordering.
        ///
        /// @param[in] p_assembly Prepared assembly defining the reference-point full-coordinate range.
        /// @param[in] p_rgc Full displacements in assembly order.
        /// @return Scalar head reference-point rotation about y, in radians.
        const auto reference_rotation = [](const Assembly &p_assembly, const torch::Tensor &p_rgc)
        {
            const auto begin = p_assembly.get_rgc_slice("RP1").first;
            return p_rgc.select(0, begin + 4);
        };
        std::cout << "Computing rotation sensitivity to all node coordinates..." << std::endl;
        const auto &definition = controller.get_definition();
        const auto &design = definition.get_parts().at("final_model")->m_parameters.m_nodes;
        /// @param[in,out] p_definition Independent inputs for the design graph.
        /// @param[in] p_nodes Coordinates of the source mesh before interpolation.
        const auto set_nodes = [](AssemblyDefinition &p_definition, const torch::Tensor &p_nodes)
        { p_definition.set_part_parameters("final_model", PartParameters(p_nodes)); };
        const StaticSensitivityAnalyzer analyzer(definition, {result});
        const auto gradient =
            analyzer.get_sensitivity({output_step}, design, set_nodes,
                                     [&](const auto &p_states)
                                     {
                                         const auto &state = p_states.at(output_step);
                                         const auto &assembly = state.get_assembly();
                                         return reference_rotation(assembly, assembly.gc_to_rgc(state.m_gc));
                                     });
        example::write_sensitivity(output / "pressure_sensitivity.csv", "final_model", design, gradient);

        const auto &model = controller.get_assembly();
        const auto rgc = model.gc_to_rgc(result.m_gc);
        std::cout << "Independent coordinates: " << result.m_gc.numel() << std::endl;

        std::cout << "Head reference-point rotation about y: " << std::setprecision(12)
                  << reference_rotation(model, rgc).item<double>() << " rad" << std::endl;
        example::write_displacements(output / "pressure_displacements.csv", model, rgc, {"final_model-1"});
        std::cout << "Saved displacements and sensitivities [" << gradient.size(0) << ",3] to " << output << std::endl;
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
