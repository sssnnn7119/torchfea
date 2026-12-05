#include "torchfea.h"
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef TORCHFEA_VIEWER
#include "view.h"
#endif
/// Raises an error if the C ABI reports failure.
/// @param[in] p_status Status from the native call.
static void check(torchfea_status p_status)
{
    if (p_status != TORCHFEA_OK)
    {
        throw std::runtime_error(torchfea_error());
    }
}
/// Runs the original pressure experiment through the installed public C ABI.
/// @param[in] p_argc Number of command-line arguments.
/// @param[in] p_argv Argument strings.
/// @return Zero on success, or a nonzero exit code on failure.
int main(int p_argc, char **p_argv)
{
    try
    {
        std::filesystem::path input = "examples/models/C3D4.inp", output = "outputs/pressure";
        std::string device = "cuda";
        bool headless = false;
        bool render = false;
        for (int arg_index = 1; arg_index < p_argc; ++arg_index)
        {
            std::string arg = p_argv[arg_index];
            if (arg == "--headless")
            {
                headless = true;
            }
            else if (arg == "--render")
            {
                render = true;
            }
            else if (arg == "--device" && arg_index + 1 < p_argc)
            {
                device = p_argv[++arg_index];
            }
            else if (arg == "--input" && arg_index + 1 < p_argc)
            {
                input = p_argv[++arg_index];
            }
            else if (arg == "--output" && arg_index + 1 < p_argc)
            {
                output = p_argv[++arg_index];
            }
            else
            {
                throw std::invalid_argument("Usage: pressure_benchmark [--input MODEL.inp] [--output "
                                            "DIR] [--device cuda|cuda:N|cpu] [--headless] [--render]");
            }
        }
        torchfea_model *raw_model = nullptr;
        check(torchfea_read_inp(input.string().c_str(), &raw_model));
        std::unique_ptr<torchfea_model, decltype(&torchfea_free_model)> model(raw_model, torchfea_free_model);
        check(torchfea_set_solver_device(model.get(), device.c_str()));
        check(torchfea_set_solver_options(model.get(), 1e-8, 10000));
        constexpr auto instance = "final_model";
        check(torchfea_add_pressure(model.get(), instance, "surface_1_All", 0.06, "pressure-1"));
        check(torchfea_fix_nodes(model.get(), instance, "surface_0_Bottom"));
        int32_t reference;
        check(torchfea_add_reference_point(model.get(), 0, 0, 80, &reference));
        check(torchfea_couple(model.get(), instance, "surface_0_Head", reference));
        std::filesystem::create_directories(output);
        const auto base = (output / input.stem()).string();
        check(torchfea_enable_logging(TORCHFEA_LOG_INFO, (base + ".log").c_str(), TORCHFEA_LOG_DEBUG));
        check(torchfea_save_model(model.get(), (base + "_model.npz").c_str()));
        torchfea_result *raw_result = nullptr;
        check(torchfea_solve_equilibrium(model.get(), nullptr, 0, nullptr, &raw_result));
        std::unique_ptr<torchfea_result, decltype(&torchfea_free_result)> result(raw_result,
                                                                                 torchfea_free_result);
        check(torchfea_save_result(result.get(), (base + "_results.npz").c_str()));
        if (!headless || render)
        {
#ifdef TORCHFEA_VIEWER
            torchfea_mesh_view mesh{};
            check(torchfea_mesh(model.get(), "surface_0_All", &mesh));
            std::vector<double> displacement(3 * mesh.m_node_count);
            check(torchfea_displacement(result.get(), displacement.data(), displacement.size()));
            show_mesh(mesh, displacement, render ? output : std::filesystem::path{});
#else
            throw std::runtime_error("Build with TORCHFEA_VIEWER=ON or pass --headless");
#endif
        }
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
