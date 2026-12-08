#include "converters/inp.h"
#include "logging.h"
#include "model/boundarys/boundary_condition.h"
#include "model/constraints/couple.h"
#include "model/loads/pressure.h"
#include "model/reference_point.h"
#include "solver/static/solver.h"

#include <cstdlib>
#include <filesystem>
#include <exception>
#include <iostream>
#include <memory>
#include <string>

int main()
{
    using namespace torchfea;
    try
    {
        c10::set_default_dtype(c10::scalarTypeToTypeMeta(at::kDouble));

        const std::filesystem::path input("example/cpp/models/C3D4.inp");
        const torch::Device device("cuda:0"); // Use "cuda:0" for the first GPU.
        const auto name = input.stem().string();
        const auto log_file = input.parent_path() / (name + ".log");
        enable_logging(LogLevel::info, log_file, LogLevel::debug);
        inp::FEA_INP fem;
        fem.read_inp(input);
        const auto fe = from_inp(fem);
        fe->m_solver = std::make_shared<StaticImplicitSolver>(10000, 1e-8);

        fe->m_assembly->add_load(std::make_shared<Pressure>("final_model", "surface_1_All", 0.06),
                                 "pressure-1");
        fe->m_assembly->add_boundary(std::make_shared<Boundary_Condition>("final_model", "surface_0_Bottom"));
        const auto rp = fe->m_assembly->add_reference_point(
            std::make_shared<ReferencePoint>(torch::tensor({0., 0., 80.})));
        fe->m_assembly->add_constraint(std::make_shared<Couple>("final_model", "surface_0_Head", rp));

        fe->save_model(input.parent_path() / (name + "_model.npz"));
        if (device.is_cuda())
        {
            fe->initialize();
            fe->change_device(device);
        }
        const auto result = fe->solve({}, /*p_if_initialize=*/!device.is_cuda());
        result->save(input.parent_path() / (name + "_results.npz"));
        return result->m_converged ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
