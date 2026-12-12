#include "assembly/constraints/couple.h"
#include "assembly/loads/body_force.h"
#include "inp/inp.h"
#include "logging.h"
#include "output.h"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

int main(const int p_argc, char **p_argv)
{
    using namespace torchfea;
    try
    {
        const std::filesystem::path input = p_argc > 1 ? p_argv[1] : "example/models";
        const std::filesystem::path output = p_argc > 2 ? p_argv[2] : "build/example/output/element_test";
        const torch::Device device(p_argc > 3 ? p_argv[3] : "cpu");
        std::filesystem::create_directories(output);
        enable_logging(LogLevel::info, output / "element_test.log", LogLevel::debug);

        std::ofstream summary;
        summary.exceptions(std::ios::badbit | std::ios::failbit);
        summary.open(output / "element_results.csv");
        summary << "element,ux,uy,uz,rx,ry,rz\n" << std::setprecision(17);
        for (const std::string element : {"C3D10", "C3D15", "C3D20", "C3D4", "C3D6", "C3D8"})
        {
            std::cout << "Solving " << element << std::endl;
            const auto name = "element_c3d" + element.substr(3);
            const auto part = inp::FeaInp::from_inp(input / (name + ".inp")).to_part("Part-1");
            const auto coordinates = part->m_parameters.m_nodes.select(1, 2);
            const auto z = coordinates.accessor<double, 1>();
            for (int64_t i = 0; i < z.size(0); ++i)
            {
                if (std::abs(z[i]) < 0.1)
                {
                    part->m_node_sets["bottom"].push_back(i);
                }
                if (std::abs(z[i] - 100.) < 0.1)
                {
                    part->m_node_sets["top"].push_back(i);
                }
            }

            AssemblyDefinition assembly;
            assembly.m_parts_def["Part-1"] = part;
            assembly.m_instances_def["Part-1"] = std::make_shared<InstanceDefinition>("Part-1");
            assembly.m_boundaries_def["base"] = std::make_shared<BoundaryConditionDefinition>("Part-1", "bottom");
            assembly.m_reference_points_def["RP1"] = std::make_shared<ReferencePointDefinition>(
                ReferencePointParameters(torch::tensor({0., 0., 100.}, torch::kDouble)));
            assembly.m_constraints_def["head"] = std::make_shared<CoupleDefinition>("Part-1", "top", "RP1");
            assembly.m_loads_def["body_force"] = std::make_shared<BodyForceDefinition>("Part-1", element);

            StaticOptions options;
            options.m_tolerance = 1e-6;
            options.m_worker_devices = {device};
            FEAController controller(std::move(assembly), options);
            const auto force = std::make_shared<BodyForceParameters>(torch::tensor({9.8e-6, 0., 0.}, torch::kDouble));
            controller.get_solver().add_step({name, {{"body_force", force}}});
            controller.save_model(output / (name + ".tfea"));
            controller.solve();
            const auto values = example::save_result(output, name, controller, {"Part-1"}, "RP1");
            summary << element;
            for (int64_t i = 0; i < values.numel(); ++i)
            {
                summary << ',' << values[i].item<double>();
            }
            summary << '\n';
        }
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
