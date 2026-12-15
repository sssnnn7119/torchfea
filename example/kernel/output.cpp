#include "output.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace example
{
    namespace
    {
        /// Writes a three-component field and the matching reference positions.
        /// @param[in,out] p_file Open CSV stream.
        /// @param[in] p_name Source part or instance name.
        /// @param[in] p_nodes CPU reference coordinates [node,3].
        /// @param[in] p_field CPU field values [node,3].
        void write_rows(std::ostream &p_file, const std::string &p_name, const torch::Tensor &p_nodes,
                        const torch::Tensor &p_field)
        {
            const auto x = p_nodes.accessor<double, 2>();
            const auto field = p_field.accessor<double, 2>();
            for (int64_t i = 0; i < p_nodes.size(0); ++i)
            {
                p_file << p_name << ',' << i << ',' << x[i][0] << ',' << x[i][1] << ',' << x[i][2] << ',' << field[i][0]
                       << ',' << field[i][1] << ',' << field[i][2] << '\n';
            }
        }
    } // namespace

    void write_sensitivity(const std::filesystem::path &p_path, const std::string &p_part, const torch::Tensor &p_nodes,
                           const torch::Tensor &p_gradient)
    {
        std::ofstream file(p_path);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << "part,node_index,x,y,z,dJ_dx,dJ_dy,dJ_dz\n" << std::setprecision(17);
        write_rows(file, p_part, p_nodes, p_gradient);
        file.close();
    }

    void write_material_sensitivity(const std::filesystem::path &p_path, const std::string &p_part,
                                    const std::string &p_element, const std::string &p_material,
                                    const torch::Tensor &p_moduli, const torch::Tensor &p_gradient)
    {
        std::ofstream file(p_path);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << "part,element,material,mu,kappa,dJ_dmu,dJ_dkappa\n" << std::setprecision(17);
        file << p_part << ',' << p_element << ',' << p_material << ',' << p_moduli[0].item<double>() << ','
             << p_moduli[1].item<double>() << ',' << p_gradient[0].item<double>() << ',' << p_gradient[1].item<double>()
             << '\n';
        file.close();
    }

    void write_displacements(const std::filesystem::path &p_path, const torchfea::Assembly &p_assembly,
                             const torch::Tensor &p_rgc, const std::vector<std::string> &p_instances)
    {
        std::ofstream file(p_path);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << "instance,node_index,x,y,z,ux,uy,uz\n" << std::setprecision(17);
        for (const auto &name : p_instances)
        {
            const auto &instance = p_assembly.get_instance(name);
            const auto [begin, end] = instance.get_rgc_slice();
            const auto displacement = p_rgc.slice(0, begin, end).reshape({-1, 3});
            std::cout << name << " max Ux = " << std::setprecision(12) << displacement.select(1, 0).max().item<double>()
                      << '\n';
            write_rows(file, name, instance.get_nodes(), displacement);
        }
        file.close();
    }

    torch::Tensor save_result(const std::filesystem::path &p_output, const std::string &p_name,
                              torchfea::FEAController &p_controller, const std::vector<std::string> &p_instances,
                              const std::string &p_point)
    {
        const auto &result = p_controller.get_solver().get_result(p_name);
        if (!result.m_converged)
        {
            throw std::runtime_error(p_name + " did not converge");
        }
        result.save(p_output / (p_name + ".tres"));
        const auto &assembly = p_controller.get_assembly();
        const auto rgc = assembly.gc_to_rgc(result.m_gc);
        write_displacements(p_output / (p_name + "_displacements.csv"), assembly, rgc, p_instances);
        if (p_point.empty())
        {
            return {};
        }
        const auto [begin, end] = assembly.get_rgc_slice(p_point);
        const auto values = rgc.slice(0, begin, end);
        std::cout << p_point << " [ux, uy, uz, rx, ry, rz] = " << values << '\n';
        return values;
    }
} // namespace example
