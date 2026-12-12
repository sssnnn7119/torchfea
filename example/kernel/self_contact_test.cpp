#include "assembly/constraints/couple.h"
#include "assembly/loads/contact_self.h"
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
        const std::filesystem::path input = p_argc > 1 ? p_argv[1] : "example/models/self_contact_c3d4.inp";
        const std::filesystem::path output = p_argc > 2 ? p_argv[2] : "build/example/output/self_contact_test";
        const torch::Device device(p_argc > 3 ? p_argv[3] : "cpu");
        std::filesystem::create_directories(output);
        enable_logging(LogLevel::info, output / "self_contact_test.log", LogLevel::debug);

        const auto deck = inp::FeaInp::from_inp(input);
        AssemblyDefinition assembly;
        assembly.m_parts_def["final_model"] = deck.to_part("final_model");
        assembly.m_instances_def["final_model"] = std::make_shared<InstanceDefinition>("final_model");
        assembly.m_boundaries_def["base"] =
            std::make_shared<BoundaryConditionDefinition>("final_model", "surface_0_Bottom");
        assembly.m_reference_points_def["RP1"] = std::make_shared<ReferencePointDefinition>(
            ReferencePointParameters(torch::tensor({0., 0., 70.}, torch::kDouble)));
        assembly.m_constraints_def["head"] = std::make_shared<CoupleDefinition>("final_model", "surface_0_Head", "RP1");
        assembly.m_loads_def["pressure"] = std::make_shared<PressureDefinition>("final_model", "surface_1_All");

        WorkCondition step{"self_contact", {}};
        step.m_load_parameters["pressure"] = std::make_shared<PressureParameters>(torch::tensor(0.06, torch::kDouble));
        for (int i = 0; i < 4; ++i)
        {
            const auto name = "self_contact_" + std::to_string(i);
            const auto surface = "surface_" + std::to_string(i) + "_All";
            assembly.m_loads_def[name] = std::make_shared<ContactSelfDefinition>("final_model", surface);
            step.m_load_parameters[name] = std::make_shared<ContactSelfParameters>();
        }

        StaticOptions options;
        options.m_tolerance = 1e-3;
        options.m_worker_devices = {device};
        FEAController controller(std::move(assembly), options);
        controller.get_solver().add_step(std::move(step));
        controller.save_model(output / "self_contact.tfea");
        controller.solve();
        example::save_result(output, "self_contact", controller, {"final_model"}, "RP1");
        return EXIT_SUCCESS;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
