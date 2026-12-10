#include "controller.h"
#include "inp/inp.h"
#include "model/boundarys/boundary_condition.h"
#include "model/constraints/couple.h"
#include "model/instance.h"
#include "model/loads/pressure.h"
#include "model/reference_point.h"
#include "solver/static/solver.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int p_argc, char **p_argv)
{
    using namespace torchfea;
    try
    {
        const char *input = p_argc > 1 ? p_argv[1] : "example/models/C3D4.inp";
        const char *sensitivity_path = p_argc > 3 ? p_argv[3] : "build/pressure_sensitivity.csv";
        if (p_argc <= 3)
        {
            std::filesystem::create_directories("build");
        }
        const torch::Device device(p_argc > 4 ? p_argv[4] : "cpu");
        c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));

        const auto deck = inp::FeaInp::from_inp(input);
        const auto controller = deck.to_controller(false);
        const auto assembly = controller->m_assembly;
        const auto zero_placement = torch::zeros({3}, torch::kDouble);
        assembly->add_instance(std::make_shared<Instance>("final_model", zero_placement, zero_placement),
                               "final_model");
        const auto solver = std::make_shared<StaticImplicitSolver>(10000, 1e-8);
        controller->m_solver = solver;
        assembly->add_load(std::make_shared<Pressure>("final_model", "surface_1_All", .06), "pressure-1");
        assembly->add_boundary(std::make_shared<BoundaryCondition>("final_model", "surface_0_Bottom"),
                               "fixed-bottom");
        assembly->add_reference_point(std::make_shared<ReferencePoint>(torch::tensor({0., 0., 80.})),
                                      "head-rp");
        assembly->add_constraint(std::make_shared<Couple>("final_model", "surface_0_Head", "head-rp"),
                                 "head-couple");

        controller->initialize();
        controller->change_device(device);
        const auto result = std::dynamic_pointer_cast<StaticResult>(controller->solve({}, false));
        std::cout << "Converged: " << (result->m_converged ? "yes" : "no") << '\n';
        if (!result->m_converged)
        {
            return EXIT_FAILURE;
        }
        if (p_argc > 2)
        {
            result->save(p_argv[2]);
        }
        std::cout << "Head reference-point rotation about y: " << std::setprecision(12)
                  << result->m_GC.select(0, -2).item<double>() << " rad\n";

        // As in the Python example: design = part.nodes, objective = result.GC[-2].
        const auto design_vars = assembly->get_part("final_model")->m_nodes;
        const auto apply_node_coordinates = [](Assembly &p_assembly, const torch::Tensor &p_design_vars)
        {
            p_assembly.get_part("final_model")->m_nodes = p_design_vars;
        };
        const auto reference_rotation = [](StaticResult &p_result, Assembly &p_assembly)
        {
            (void)p_assembly;
            return p_result.m_GC.select(0, -2);
        };
        const auto gradient =
            solver->get_sensitivity(*result, design_vars, apply_node_coordinates, reference_rotation);

        // The gradient has the same [node, xyz] shape as the part coordinates.
        const auto coordinates = design_vars.detach().cpu().contiguous();
        const auto derivatives = gradient.cpu().contiguous();
        const auto coordinate_values = coordinates.accessor<double, 2>();
        const auto derivative_values = derivatives.accessor<double, 2>();
        std::ofstream csv(sensitivity_path);
        if (!csv)
        {
            throw std::runtime_error("Cannot open sensitivity CSV.");
        }
        csv << "part,node_index,x,y,z,dRy_dx,dRy_dy,dRy_dz\n" << std::setprecision(17);
        for (int64_t node_index = 0; node_index < coordinates.size(0); ++node_index)
        {
            csv << "final_model," << node_index << ',' << coordinate_values[node_index][0] << ','
                << coordinate_values[node_index][1] << ',' << coordinate_values[node_index][2] << ','
                << derivative_values[node_index][0] << ',' << derivative_values[node_index][1] << ','
                << derivative_values[node_index][2] << '\n';
        }
        std::cout << "Saved sensitivities for " << coordinates.size(0) << " nodes to " << sensitivity_path
                  << '\n';
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
