#include "assembly/loads/pressure.h"
#include "inp/inp.h"
#include "logging.h"
#include "output.h"

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

int main(const int p_argc, char **p_argv)
{
    using namespace torchfea;
    try
    {
        const std::filesystem::path input = p_argc > 1 ? p_argv[1] : "example/models/surface_c3d8.inp";
        const std::filesystem::path output = p_argc > 2 ? p_argv[2] : "build/example/output/surface_test";
        const torch::Device device(p_argc > 3 ? p_argv[3] : "cpu");
        std::filesystem::create_directories(output);
        enable_logging(LogLevel::info, output / "surface_test.log", LogLevel::debug);

        const auto deck = inp::FeaInp::from_inp(input);
        AssemblyDefinition assembly;
        assembly.add_part(deck.to_part("final_model"), "final_model");
        assembly.add_instance(InstanceDefinition("final_model"), "final_model");
        const InstanceParameters placement(torch::tensor({40., 0., 0.}, torch::kDouble));
        assembly.add_part(deck.to_part("Part-2"), "Part-2");
        assembly.add_instance(InstanceDefinition("Part-2", placement), "Part-2");
        assembly.add_boundary(BoundaryConditionDefinition("Part-2", "fix"), "fixed_block");
        assembly.add_boundary(BoundaryConditionDefinition("final_model", "surface_0_Bottom"), "base");
        assembly.add_load(PressureDefinition("Part-2", "surfacepressure"), "pressure");

        WorkCondition step{"surface", {}};
        step.m_load_parameters["pressure"] =
            std::make_shared<PressureParameters>(torch::tensor(0.0005, torch::kDouble));

        StaticOptions options;
        options.m_tolerance = 1e-3;
        options.m_worker_devices = {device};
        FEAController controller(std::move(assembly), options);
        controller.get_solver().add_step(std::move(step));
        controller.save_model(output / "surface.tfea");
        controller.solve();
        example::save_result(output, "surface", controller, {"Part-2"});
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
