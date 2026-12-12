#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "controller.h"
#include "inp/inp.h"
#include "logging.h"
#include "solver/sparse_solver.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

namespace
{
    /// Exports all reference coordinates and reference-point rotation derivatives.
    ///
    /// @param[in] p_path Destination CSV file in the example output directory.
    /// @param[in] p_nodes Original reference coordinates [node,3].
    /// @param[in] p_gradient Total derivative of the y rotation, shape [node,3].
    void write_sensitivity(const std::filesystem::path &p_path, const torch::Tensor &p_nodes,
                           const torch::Tensor &p_gradient)
    {
        const auto nodes = p_nodes.detach().cpu().contiguous();
        const auto gradient = p_gradient.detach().cpu().contiguous();
        const auto coordinates = nodes.accessor<double, 2>();
        const auto derivatives = gradient.accessor<double, 2>();
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path);
        file << "part,node_index,x,y,z,dRy_dx,dRy_dy,dRy_dz\n"
             << std::setprecision(17);
        for (int64_t node_index = 0; node_index < nodes.size(0); ++node_index)
        {
            file << "final_model," << node_index;
            for (int axis = 0; axis < 3; ++axis)
            {
                file << ',' << coordinates[node_index][axis];
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                file << ',' << derivatives[node_index][axis];
            }
            file << '\n';
        }
        file.close();
    }

    /// Exports the instance's full nodal displacements after constraint reconstruction.
    ///
    /// @param[in] p_path Destination CSV file in the example output directory.
    /// @param[in] p_runtime Prepared assembly with the final work condition applied.
    /// @param[in] p_gc Converged reduced displacement vector.
    void write_displacements(const std::filesystem::path &p_path, const torchfea::AssemblyRuntime &p_runtime,
                             const torch::Tensor &p_gc)
    {
        const auto nodes = p_runtime.get_instance("final_model-1").get_nodes().detach().cpu().contiguous();
        const auto [begin, end] = p_runtime.get_rgc_slice("final_model-1");
        const auto displacements =
            p_runtime.gc_to_rgc(p_gc).slice(0, begin, end).reshape({-1, 3}).detach().cpu().contiguous();
        const auto coordinates = nodes.accessor<double, 2>();
        const auto values = displacements.accessor<double, 2>();
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path);
        file << "part,node_index,x,y,z,ux,uy,uz\n"
             << std::setprecision(17);
        for (int64_t node_index = 0; node_index < nodes.size(0); ++node_index)
        {
            file << "final_model," << node_index;
            for (int axis = 0; axis < 3; ++axis)
            {
                file << ',' << coordinates[node_index][axis];
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                file << ',' << values[node_index][axis];
            }
            file << '\n';
        }
        file.close();
    }
} // namespace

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
        assembly.m_parts_def["final_model"] = inp::FeaInp::from_inp(input).to_part("final_model");
        assembly.m_instances_def["final_model-1"] = std::make_shared<InstanceDefinition>("final_model");
        assembly.m_reference_points_def["RP1"] = std::make_shared<ReferencePointDefinition>(
            ReferencePointParameters(torch::tensor({0., 0., 80.}, torch::kDouble)));
        assembly.m_constraints_def["head"] =
            std::make_shared<CoupleDefinition>("final_model-1", "surface_0_Head", "RP1");
        assembly.m_boundaries_def["fixed"] =
            std::make_shared<BoundaryConditionDefinition>("final_model-1", "surface_0_Bottom");
        assembly.m_loads_def["pressure"] =
            std::make_shared<PressureDefinition>("final_model-1", "surface_1_All");

        StaticOptions options;
        options.m_tolerance = 1e-8;
        options.m_worker_devices = {torch::kCPU, torch::kCPU, device, device};
        FEAController controller(std::move(assembly), options);
        auto &solver = controller.get_solver();
        for (int route = 1; route <= 4; ++route)
        {
            const auto prefix = "route_" + std::to_string(route);
            const auto root = prefix + "_0.04kPa";
            solver.add_step({root, {{"pressure", std::make_shared<PressureParameters>(torch::tensor(.04, torch::kDouble))}}});
            solver.add_step({prefix + "_0.06kPa",
                             {{"pressure", std::make_shared<PressureParameters>(torch::tensor(.06, torch::kDouble))}}},
                            root);
        }
        controller.save_model(output / "pressure.tfea");
        std::cout << "Nodes: " << controller.get_definition().m_parts_def.at("final_model")->m_parameters.m_nodes.size(0)
                  << "; workers: cpu, cpu, " << device << ", " << device << std::endl;
        std::cout << SparseSolver::pardiso_diagnostic() << std::endl;
        std::cout << "Solving pressure equilibrium..." << std::endl;
        controller.solve();
        // Export the final equilibrium of the first route.
        const std::string output_step = "route_1_0.06kPa";
        const auto &result = solver.get_result(output_step);
        result.save(output / "pressure.tres");
        std::cout << "Converged: " << (result.m_converged ? "yes" : "no")
                  << "; load factor: " << result.m_factor << std::endl;
        if (!result.m_converged)
        {
            return EXIT_FAILURE;
        }

        const auto &runtime = controller.get_assembly().get_runtime(result.m_execution_device);
        const auto gc = result.m_gc.to(runtime.get_device());
        std::cout << "Independent coordinates: " << result.m_gc.numel() << std::endl;

        /// Reads the physical y rotation independently of reduced-coordinate ordering.
        ///
        /// @param[in] p_runtime Prepared assembly defining the reference-point full-coordinate range.
        /// @param[in] p_gc Independent displacements with the objective's differentiation graph.
        /// @return Scalar head reference-point rotation about y, in radians.
        const auto reference_rotation = [](const AssemblyRuntime &p_runtime, const torch::Tensor &p_gc)
        {
            const auto begin = p_runtime.get_rgc_slice("RP1").first;
            return p_runtime.gc_to_rgc(p_gc).select(0, begin + 4);
        };
        std::cout << "Head reference-point rotation about y: " << std::setprecision(12)
                  << reference_rotation(runtime, gc).item<double>() << " rad" << std::endl;
        write_displacements(output / "pressure_displacements.csv", runtime, gc);
        std::cout << "Computing rotation sensitivity to all node coordinates..." << std::endl;
        auto &part = controller.get_assembly().get_part("final_model");
        const auto design = part.get_parameters().m_nodes;
        /// @param[in,out] p_assembly Independent assembly used for the design graph.
        /// @param[in] p_nodes Coordinates of the source mesh before interpolation.
        const auto set_nodes = [](Assembly &p_assembly, const torch::Tensor &p_nodes)
        {
            p_assembly.get_part("final_model").set_parameters(PartParameters(p_nodes));
        };
        const auto gradient = controller.get_sensitivity_analyzer().get_sensitivity(
            {output_step}, design, set_nodes, [&](const auto &p_states)
            {
                const auto &state = p_states.at(output_step);
                return reference_rotation(state.m_runtime, state.m_gc); });
        write_sensitivity(output / "pressure_sensitivity.csv", design, gradient);
        std::cout << "Saved displacements and sensitivities [" << gradient.size(0) << ",3] to " << output
                  << std::endl;
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
