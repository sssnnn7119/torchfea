#include "output.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace example
{
    torch::Tensor save_result(const std::filesystem::path &p_output, const std::string &p_name,
                              const torchfea::FEAController &p_controller,
                              const std::vector<std::string> &p_instances, const std::string &p_point)
    {
        const auto &result = p_controller.get_solver().get_result(p_name);
        result.save(p_output / (p_name + ".tres"));
        if (!result.m_converged)
        {
            throw std::runtime_error(p_name + " stopped at load factor " + std::to_string(result.m_factor));
        }
        const auto &runtime = p_controller.get_assembly().get_runtime(result.m_execution_device);
        const auto rgc = runtime.gc_to_rgc(result.m_gc.to(runtime.get_device())).cpu();
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_output / (p_name + "_displacements.csv"));
        file << "part,node_index,x,y,z,ux,uy,uz\n" << std::setprecision(17);
        for (const auto &name : p_instances)
        {
            const auto nodes = runtime.get_instance(name).get_nodes().cpu();
            const auto [begin, end] = runtime.get_rgc_slice(name);
            const auto displacement = rgc.slice(0, begin, end).reshape({-1, 3});
            std::cout << name << " max Ux = " << std::setprecision(12)
                      << displacement.select(1, 0).max().item<double>() << '\n';
            const auto x = nodes.accessor<double, 2>();
            const auto u = displacement.accessor<double, 2>();
            for (int64_t i = 0; i < nodes.size(0); ++i)
            {
                file << name << ',' << i << ',' << x[i][0] << ',' << x[i][1] << ',' << x[i][2]
                     << ',' << u[i][0] << ',' << u[i][1] << ',' << u[i][2] << '\n';
            }
        }
        if (p_point.empty())
        {
            return {};
        }
        const auto [begin, end] = runtime.get_rgc_slice(p_point);
        const auto values = rgc.slice(0, begin, end);
        std::cout << p_point << " [ux, uy, uz, rx, ry, rz] = " << values << '\n';
        return values;
    }
}  // namespace example
