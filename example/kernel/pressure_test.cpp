#include "controller.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/pressure.h"
#include "inp/inp.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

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
        file << "part,node_index,x,y,z,dRy_dx,dRy_dy,dRy_dz\n" << std::setprecision(17);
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
        const auto nodes = p_runtime.get_instance("final_model").get_nodes().detach().cpu().contiguous();
        const auto [begin, end] = p_runtime.get_rgc_slice("final_model");
        const auto displacements =
            p_runtime.gc_to_rgc(p_gc).slice(0, begin, end).reshape({-1, 3}).detach().cpu().contiguous();
        const auto coordinates = nodes.accessor<double, 2>();
        const auto values = displacements.accessor<double, 2>();
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path);
        file << "part,node_index,x,y,z,ux,uy,uz\n" << std::setprecision(17);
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
}  // namespace

/// Solves the original single-part C3D4 pressure model and its full coordinate sensitivity.
///
/// @param[in] p_argc Number of command-line arguments including the executable name.
/// @param[in] p_argv Optional input INP, output directory and calculation device, in that order.
/// @return EXIT_SUCCESS after convergence and CSV export, otherwise EXIT_FAILURE.
int main(const int p_argc, char **p_argv)
{
    using namespace torchfea;
    try
    {
        const std::filesystem::path input = p_argc > 1 ? p_argv[1] : "example/models/C3D4.inp";
        const std::filesystem::path output = p_argc > 2 ? p_argv[2] : TORCHFEA_EXAMPLE_OUTPUT_DIR;
        const torch::Device device(p_argc > 3 ? p_argv[3] : "cpu");
        std::filesystem::create_directories(output);
        std::cout << "Reading " << input << std::endl;
        auto parts = inp::FeaInp::from_inp(input).to_parts();
        const auto part = parts.at("final_model");
        const auto design = part->get_nodes().requires_grad_(true);
        part->set_parameters(PartParameters(design));

        AssemblyDefinition definition;
        const auto zero_placement = torch::zeros({3}, torch::kDouble);
        definition.m_instances.emplace(
            "final_model", std::pair{std::make_unique<InstanceDefinition>(part),
                                     std::make_unique<InstanceParameters>(zero_placement, zero_placement)});
        definition.m_reference_points.emplace("head-rp",
                                              std::pair{std::make_unique<ReferencePointDefinition>(),
                                                        std::make_unique<ReferencePointParameters>(
                                                            torch::tensor({0., 0., 80.}, torch::kDouble))});
        definition.m_constraints.emplace(
            "head-couple",
            std::pair{std::make_unique<CoupleDefinition>("final_model", "surface_0_Head", "head-rp"),
                      std::make_unique<EmptyParameters>()});
        definition.m_boundaries.emplace(
            "fixed-bottom", std::pair{std::make_unique<BoundaryConditionDefinition>(
                                          "final_model", "surface_0_Bottom", std::vector<int64_t>{0, 1, 2}),
                                      std::make_unique<EmptyParameters>()});
        definition.m_loads.emplace("pressure-1",
                                   std::make_unique<PressureDefinition>("final_model", "surface_1_All"));
        StaticOptions options;
        options.m_tolerance = 1e-8;
        FEAController controller(std::move(definition), std::move(parts), options, device);
        controller.get_solver().add_step(
            {"pressure",
             {{"pressure-1", std::make_shared<PressureParameters>(torch::tensor(.06, torch::kDouble))}},
             {}});
        const auto &runtime = controller.get_assembly().get_runtime();
        std::cout << "Nodes: " << design.size(0)
                  << "; independent coordinates: " << runtime.get_initial_gc().numel()
                  << "; device: " << device << std::endl;
        std::cout << SparseSolver::pardiso_diagnostic() << std::endl;
        std::cout << "Solving pressure equilibrium..." << std::endl;
        const auto result = controller.solve().front();
        std::cout << "Converged: " << (result.m_converged ? "yes" : "no")
                  << "; load factor: " << result.m_factor << std::endl;
        if (!result.m_converged)
        {
            return EXIT_FAILURE;
        }

        /// Reads the physical y rotation independently of reduced-coordinate ordering.
        ///
        /// @param[in] p_runtime Prepared assembly defining the reference-point full-coordinate range.
        /// @param[in] p_gc Independent displacements with the objective's differentiation graph.
        /// @return Scalar head reference-point rotation about y, in radians.
        const auto reference_rotation = [](const AssemblyRuntime &p_runtime, const torch::Tensor &p_gc)
        {
            const auto begin = p_runtime.get_rgc_slice("head-rp").first;
            return p_runtime.gc_to_rgc(p_gc).select(0, begin + 4);
        };
        std::cout << "Head reference-point rotation about y: " << std::setprecision(12)
                  << reference_rotation(runtime, result.m_gc).item<double>() << " rad" << std::endl;
        write_displacements(output / "pressure_displacements.csv", runtime, result.m_gc);
        std::cout << "Computing rotation sensitivity to all node coordinates..." << std::endl;
        const auto gradient = controller.get_sensitivity("pressure", design, reference_rotation);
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
