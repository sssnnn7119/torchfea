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
#include <vector>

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
            auto part = inp::FeaInp::from_inp(input / (name + ".inp")).to_part("Part-1");
            const auto coordinates = part.m_parameters.m_nodes.select(1, 2);
            const auto z = coordinates.accessor<double, 1>();
            std::vector<int64_t> bottom, top;
            for (int64_t i = 0; i < z.size(0); ++i)
            {
                if (std::abs(z[i]) < 0.1)
                {
                    bottom.push_back(i);
                }
                if (std::abs(z[i] - 100.) < 0.1)
                {
                    top.push_back(i);
                }
            }

            part.add_node_set(std::move(bottom), "bottom");
            part.add_node_set(std::move(top), "top");
            AssemblyDefinition assembly;
            assembly.add_part(std::move(part), "Part-1");
            assembly.add_instance(InstanceDefinition("Part-1"), "Part-1");
            assembly.add_boundary(BoundaryConditionDefinition("Part-1", "bottom"), "base");
            assembly.add_reference_point(
                ReferencePointDefinition(ReferencePointParameters(torch::tensor({0., 0., 100.}, torch::kDouble))),
                "RP1");
            assembly.add_constraint(CoupleDefinition("Part-1", "top", "RP1"), "head");
            assembly.add_load(BodyForceDefinition("Part-1", element), "body_force");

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
