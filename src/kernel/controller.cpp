#include "controller.h"
#include "converters/inp.h"
#include "io/archive.h"
#include "model/assembly/mesh_builder.h"
#include "model/elements/reference_cell.h"
namespace torchfea
{
    FEAController FEAController::from_inp(FeaInp p_input)
    {
        auto parts = parts_from_inp(p_input);
        FEAController controller;
        controller.m_input = std::move(p_input);
        if (parts.size() == 1)
        {
            auto part = std::make_shared<Part>(std::move(parts.front()));
            controller.m_assembly.m_instance = {part->m_name, std::move(part)};
            return controller;
        }
        MeshBuilder builder;
        for (size_t index = 0; index < parts.size(); ++index)
        {
            const auto &part = parts[index];
            std::vector<double> coordinates;
            coordinates.reserve(3 * part.m_nodes.size());
            for (const auto &point : part.m_nodes)
                coordinates.insert(coordinates.end(), point.begin(), point.end());
            builder.add_instance(part.m_name, coordinates);
            for (const auto &[type, cells] : part.m_cells)
                builder.add_table(index, type, type, cells);
            for (const auto &[name, nodes] : part.m_node_sets)
                builder.add_table(index, name, "", nodes);
            for (const auto &[name, faces] : part.m_surface_cells)
                for (const auto &[width, indices] : faces)
                    builder.add_table(index, name, surface_name(width), indices);
        }
        auto mesh = std::make_shared<Part>(std::move(builder).finish());
        for (auto &part : parts)
            for (auto &[type, regions] : part.m_regions)
                controller.m_assembly.m_material_overrides.emplace(mesh->table_name(part.m_name, type), std::move(regions));
        controller.m_assembly.m_instance.m_part = std::move(mesh);
        return controller;
    }
    StaticResult FEAController::solve(std::optional<std::reference_wrapper<std::ostream>> p_log) const
    {
        return m_solver.solve(m_assembly, p_log);
    }
    void FEAController::save_model(const std::filesystem::path &p_path, bool p_include_source) const
    {
        save_model_archive(*this, p_path, p_include_source);
    }
    FEAController FEAController::load_model(const std::filesystem::path &p_path)
    {
        return load_model_archive(p_path);
    }
} // namespace torchfea
