#include "vtu.h"

#include "assembly/assembly.h"
#include "part/elements/dimension3/element_3d.h"
#include "solver/static/result.h"

#include <fstream>
#include <iomanip>
#include <limits>

namespace torchfea::cli
{
    namespace
    {
        int vtk_type(const int64_t p_nodes)
        {
            switch (p_nodes)
            {
            case 4: return 10;
            case 6: return 13;
            case 8: return 12;
            case 10: return 24;
            case 15: return 26;
            case 20: return 25;
            default: throw std::runtime_error("Unsupported solid in VTU export.");
            }
        }

        void write_field(std::ostream &p_out, const char *p_name, const torch::Tensor &p_values)
        {
            const auto values = p_values.cpu().contiguous();
            const auto *data = values.data_ptr<double>();
            const auto width = values.dim() == 2 ? 3 : 9;
            p_out << "<DataArray type=\"Float64\" format=\"ascii\" Name=\"" << p_name << "\" NumberOfComponents=\""
                  << width << "\">\n";
            for (int64_t i = 0; i < values.numel(); ++i)
            {
                p_out << data[i] << ((i + 1) % width ? ' ' : '\n');
            }
            p_out << "</DataArray>\n";
        }
    } // namespace

    void write_vtu(const std::filesystem::path &p_path, const Assembly &p_assembly, const StaticResult &p_result)
    {
        const torch::NoGradGuard guard;
        const auto &runtime = p_assembly.get_runtime(p_result.m_execution_device);
        const auto rgc = runtime.gc_to_rgc(p_result.m_gc.to(runtime.get_device()));
        std::ofstream out(p_path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" "
               "byte_order=\"LittleEndian\">\n<UnstructuredGrid>\n";
        for (const auto &[name, definition] : p_assembly.get_definition().get_instances())
        {
            const auto &instance = runtime.get_instance(name);
            const auto part = instance.get_part_runtime();
            const auto nodes = instance.get_nodes();
            const auto [start, end] = instance.get_rgc_slice();
            const auto displacement = rgc.slice(0, start, end).reshape({-1, 3});
            const auto rotation = instance.get_rotation_matrix();
            const auto local = displacement.matmul(rotation);

            int64_t count = 0;
            std::vector<torch::Tensor> stress, strain;
            for (const auto &[block_name, element] : part->m_elements_runtime)
            {
                const auto &solid = dynamic_cast<const Element3DRuntime &>(*element);
                count += solid.get_num_elements();
                const auto weights = solid.get_weights();
                const auto average = [&](const torch::Tensor &p_field)
                {
                    const auto mean =
                        torch::einsum("eq,eqij->eij", {weights, p_field}) / weights.sum(1).reshape({-1, 1, 1});
                    return rotation.matmul(mean).matmul(rotation.t()).cpu();
                };
                const auto F = solid.get_deformation_gradient(local);
                strain.push_back(average(.5 * (F.transpose(-2, -1).matmul(F) - torch::eye(3, F.options()))));
                stress.push_back(average(solid.get_first_piola_stress(local)));
            }
            out << "<Piece NumberOfPoints=\"" << nodes.size(0) << "\" NumberOfCells=\"" << count << "\">\n"
                << "<PointData Vectors=\"Displacement\">\n";
            write_field(out, "Displacement", displacement);
            out << "</PointData>\n<CellData>\n";
            if (count)
            {
                write_field(out, "FirstPiolaStress", torch::cat(stress));
                write_field(out, "GreenLagrangeStrain", torch::cat(strain));
            }
            out << "</CellData>\n<Points>\n";
            write_field(out, "Position", nodes);
            out << "</Points>\n<Cells>\n<DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
            for (const auto &[block_name, element] : part->m_elements_runtime)
            {
                const auto &solid = dynamic_cast<const Element3DRuntime &>(*element);
                const auto indices = solid.m_force_indices.select(2, 0).cpu().contiguous();
                const auto *data = indices.data_ptr<int64_t>();
                for (int64_t i = 0; i < indices.numel(); ++i)
                {
                    out << data[i] / 3 << ' ';
                }
            }
            out << "\n</DataArray>\n<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
            int64_t offset = 0;
            for (const auto &[block_name, element] : part->m_elements_runtime)
            {
                const auto width = element->get_num_nodes_per_element();
                for (int64_t i = 0; i < element->get_num_elements(); ++i)
                {
                    out << (offset += width) << ' ';
                }
            }
            out << "\n</DataArray>\n<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
            for (const auto &[block_name, element] : part->m_elements_runtime)
            {
                const int type = vtk_type(element->get_num_nodes_per_element());
                for (int64_t i = 0; i < element->get_num_elements(); ++i)
                {
                    out << type << ' ';
                }
            }
            out << "\n</DataArray>\n</Cells>\n</Piece>\n";
        }
        out << "</UnstructuredGrid>\n</VTKFile>\n";
        out.close();
    }
} // namespace torchfea::cli
