#include "controller.h"
#include "model/assembly/mesh_builder.h"
#include "model/assembly/analysis.h"
#include "model/elements/reference_cell.h"
#include "source.hpp"
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
namespace torchfea
{
    FEAController FEAController::from_inp(FeaInp p_input)
    {
        return std::move(p_input).to_controller();
    }
    AssemblyAnalysis FEAController::initialize() const
    {
        return m_assembly.initialize();
    }
    StaticResult FEAController::solve(std::optional<std::reference_wrapper<std::ostream>> p_log,
                                      const Vector &p_initial) const
    {
        auto potential = initialize();
        return m_solver.solve(potential, p_log, p_initial);
    }

    void FEAController::save_model(const std::filesystem::path &p_path, bool p_include_source,
                                   const std::optional<ArchiveRecordInput> &p_record) const
    {
        std::ostringstream output_stream;
        output_stream << std::setprecision(17) << "solver " << m_solver.m_tolerance << ' '
                      << m_solver.m_max_iterations << '\n';
        const auto &controls = m_solver.m_continuation;
        output_stream << "continuation " << controls.m_initial << ' ' << controls.m_maximum << ' '
                      << controls.m_minimum << ' ' << controls.m_cutback << ' ' << controls.m_growth << ' '
                      << controls.m_max_cutbacks << '\n';
        for (const auto &name : m_assembly.m_disabled_instances)
            output_stream << "disabled_instance " << std::quoted(name) << '\n';
        for (const auto &[name, nodes] : m_assembly.m_instance.m_node_set_changes)
        {
            output_stream << "node_set " << std::quoted(name) << ' '
                          << (nodes ? static_cast<int64_t>(nodes->size()) : -1);
            if (nodes)
                for (auto row : *nodes)
                    output_stream << ' ' << row;
            output_stream << '\n';
        }
        for (const auto &[type, regions] : m_assembly.m_material_overrides)
        {
            output_stream << "material_block " << std::quoted(type) << '\n';
            for (const auto &region : regions)
            {
                output_stream << "material_region " << std::quoted(type) << ' ' << std::quoted(region.m_name)
                              << ' ' << std::quoted(region.m_law) << ' ' << region.m_whole_block << ' '
                              << region.m_rows.size();
                for (int row : region.m_rows)
                    output_stream << ' ' << row;
                output_stream << ' ' << region.m_parameters.size();
                for (const auto &parameter : region.m_parameters)
                {
                    const auto value = parameter.detach().to(at::kCPU, at::kDouble).contiguous();
                    output_stream << ' ' << value.dim();
                    for (auto extent : value.sizes())
                        output_stream << ' ' << extent;
                    for (double scalar : std::span(value.const_data_ptr<double>(), value.numel()))
                        output_stream << ' ' << scalar;
                }
                output_stream << '\n';
            }
        }
        for (const auto &entry : m_assembly.m_loads)
        {
            const auto &load = entry.object();
            const auto definition = load.definition();
            output_stream << "load " << static_cast<int>(definition.m_kind) << ' ' << std::quoted(definition.m_instance)
                          << ' ' << std::quoted(definition.m_set) << ' ' << definition.m_reference << ' '
                          << std::quoted(entry.m_name);
            if (definition.m_kind == LoadKind::penalty_dof)
                output_stream << ' ' << definition.m_local_dof;
            if (definition.m_kind == LoadKind::spring_rp_rp)
                output_stream << ' ' << definition.m_second_reference;
            for (double value : load.values())
                output_stream << ' ' << value;
            output_stream << '\n';
        }
        for (const auto &boundary : m_assembly.m_boundaries)
        {
            output_stream << "boundary " << std::quoted(boundary.m_instance) << ' '
                          << std::quoted(boundary.m_node_set) << ' ' << std::quoted(boundary.m_name) << ' '
                          << boundary.m_axes << ' ' << boundary.m_reference << '\n';
        }
        for (const auto &reference : m_assembly.m_reference_points)
        {
            output_stream << "rp " << reference.m_location[0] << ' ' << reference.m_location[1] << ' '
                          << reference.m_location[2] << ' ' << std::quoted(reference.m_name) << '\n';
        }
        for (const auto &couple : m_assembly.m_constraints)
        {
            output_stream << "couple " << std::quoted(couple.m_instance) << ' '
                          << std::quoted(couple.m_node_set) << ' ' << couple.m_reference_point << ' '
                          << std::quoted(couple.m_name) << '\n';
        }
        Archive::Fields fields{{"input", Archive::encode_bytes(m_input.m_text)},
                               {"setup", Archive::encode_bytes(output_stream.str())}};
        if (m_input.m_text.empty())
            fields["mesh_layout"] = Archive::encode_bytes(MeshBuilder::encode_layout(*m_assembly.m_instance.m_part));
        const auto &nodes = m_assembly.m_instance.m_part->m_nodes;
        fields["nodes"] = Archive::encode_array(std::span(nodes));
        if (p_include_source)
        {
            fields["source_code"] = Archive::encode_bytes(kernel_source());
        }
        Archive::write(p_path, std::move(fields), p_record);
    }

    FEAController FEAController::load_model(const std::filesystem::path &p_path)
    {
        const Archive archive(p_path);
        FEAController controller;
        const bool placed = archive.contains("mesh_layout");
        if (placed)
            controller.m_assembly.m_instance.m_part = std::make_shared<Part>(
                MeshBuilder::decode_layout(archive.read_bytes("mesh_layout"), archive.read_array<Point>("nodes")));
        else
            controller = FEAController::from_inp({archive.read_bytes("input")});
        if (!placed && archive.contains("nodes"))
        {
            auto nodes = archive.read_array<Point>("nodes");
            auto &instance = controller.m_assembly.m_instance;
            if (nodes.size() != instance.m_part->m_nodes.size())
                throw std::runtime_error("Archived reference nodes do not match the mesh");
            auto part = std::make_shared<Part>(*instance.m_part);
            part->m_nodes = std::move(nodes);
            instance.m_part = std::move(part);
        }
        std::vector<Load> load_records;
        std::istringstream input_stream(archive.read_bytes("setup"));
        for (std::string key; input_stream >> key;)
        {
            if (key == "solver")
            {
                input_stream >> controller.m_solver.m_tolerance >> controller.m_solver.m_max_iterations;
            }
            else if (key == "continuation")
            {
                auto &c = controller.m_solver.m_continuation;
                input_stream >> c.m_initial >> c.m_maximum >> c.m_minimum >> c.m_cutback >> c.m_growth >>
                    c.m_max_cutbacks;
                c.validate();
            }
            else if (key == "disabled_instance")
            {
                std::string name;
                if (!(input_stream >> std::quoted(name)))
                    throw std::invalid_argument("Invalid archived instance");
                controller.m_assembly.m_disabled_instances.emplace(std::move(name));
            }
            else if (key == "node_set")
            {
                std::string name;
                int64_t count;
                if (!(input_stream >> std::quoted(name) >> count) || count < -1)
                    throw std::runtime_error("Invalid archived node set");
                auto &instance = controller.m_assembly.m_instance;
                std::optional<std::vector<int>> rows;
                if (count >= 0)
                    rows.emplace();
                for (int64_t i = 0; i < count; ++i)
                {
                    int row;
                    if (!(input_stream >> row) || row < 0 ||
                        static_cast<size_t>(row) >= instance.m_part->m_nodes.size())
                        throw std::runtime_error("Invalid archived node row");
                    rows->push_back(row);
                }
                instance.m_node_set_changes[name] = std::move(rows);
            }
            else if (key == "material_block" || key == "material_region")
            {
                std::string type;
                input_stream >> std::quoted(type);
                const auto &part = *controller.m_assembly.m_instance.m_part;
                const auto cell_count = part.m_cells.at(type).size() / reference_cell(part.block_type(type)).m_coefficients.size();
                auto &regions = controller.m_assembly.m_material_overrides[type];
                if (key == "material_region")
                {
                    MaterialRegion region;
                    size_t count;
                    if (!(input_stream >> std::quoted(region.m_name) >> std::quoted(region.m_law) >>
                          region.m_whole_block >> count) ||
                        count > cell_count)
                        throw std::runtime_error("Invalid archived material region");
                    for (size_t i = 0; i < count; ++i)
                    {
                        int row;
                        if (!(input_stream >> row) || row < 0 || static_cast<size_t>(row) >= cell_count)
                            throw std::runtime_error("Invalid archived material row");
                        region.m_rows.push_back(row);
                    }
                    if (!(input_stream >> count) || count > 4)
                        throw std::runtime_error("Invalid parameter count");
                    for (size_t i = 0; i < count; ++i)
                    {
                        size_t dims;
                        std::vector<int64_t> shape;
                        size_t size = 1;
                        if (!(input_stream >> dims) || dims > 2)
                            throw std::runtime_error("Invalid archived material rank");
                        for (size_t j = 0; j < dims; ++j)
                        {
                            size_t extent;
                            if (!(input_stream >> extent) || extent == 0 || extent > INT_MAX / size)
                                throw std::runtime_error("Invalid archived material dimensions");
                            size *= extent;
                            shape.push_back(extent);
                        }
                        std::vector<double> values;
                        for (size_t j = 0; j < size; ++j)
                        {
                            double value;
                            if (!(input_stream >> value))
                                throw std::runtime_error("Invalid material parameter");
                            values.push_back(value);
                        }
                        region.m_parameters.push_back(at::tensor(values, at::kDouble).reshape(shape));
                    }
                    regions.push_back(std::move(region));
                }
            }
            else if (key == "load")
            {
                int kind;
                Load load;
                if (!(input_stream >> kind >> std::quoted(load.m_instance) >> std::quoted(load.m_set) >>
                      load.m_reference >> std::quoted(load.m_name)) ||
                    kind < 0 || kind > static_cast<int>(LoadKind::spring_rp_point))
                    throw std::runtime_error("Invalid archived load kind");
                load.m_kind = static_cast<LoadKind>(kind);
                if (load.m_kind == LoadKind::penalty_dof)
                    input_stream >> load.m_local_dof;
                if (load.m_kind == LoadKind::spring_rp_rp)
                    input_stream >> load.m_second_reference;
                std::vector<double> values(load.parameter_count());
                for (auto &value : values)
                    input_stream >> value;
                load.m_parameters = at::tensor(values, at::kDouble);
                load_records.push_back(std::move(load));
            }
            else if (key == "pressure")
            {
                Load load{.m_kind = LoadKind::pressure};
                double value = 0.0;
                input_stream >> std::quoted(load.m_instance) >> std::quoted(load.m_set) >>
                    value >> std::quoted(load.m_name);
                load.m_parameters = at::tensor({value}, at::kDouble);
                load_records.push_back(std::move(load));
            }
            else if (key == "boundary")
            {
                BoundaryDefinition boundary;
                input_stream >> std::quoted(boundary.m_instance) >> std::quoted(boundary.m_node_set);
                std::string suffix;
                std::getline(input_stream, suffix);
                std::istringstream extra(suffix);
                extra >> std::quoted(boundary.m_name);
                int axes, reference;
                if (extra >> axes >> reference)
                {
                    boundary.m_axes = axes;
                    boundary.m_reference = reference;
                }
                controller.m_assembly.m_boundaries.push_back(boundary);
            }
            else if (key == "rp")
            {
                ReferencePoint reference;
                for (auto &coordinate : reference.m_location)
                {
                    input_stream >> coordinate;
                }
                std::string suffix;
                std::getline(input_stream, suffix);
                std::istringstream(suffix) >> std::quoted(reference.m_name);
                controller.m_assembly.m_reference_points.push_back(reference);
            }
            else if (key == "couple")
            {
                Couple couple;
                input_stream >> std::quoted(couple.m_instance) >> std::quoted(couple.m_node_set) >>
                    couple.m_reference_point;
                std::string suffix;
                std::getline(input_stream, suffix);
                std::istringstream(suffix) >> std::quoted(couple.m_name);
                controller.m_assembly.m_constraints.push_back(couple);
            }
            else
            {
                throw std::runtime_error("Unknown archived object " + key);
            }
            if (!input_stream)
            {
                throw std::runtime_error("Invalid archived " + key);
            }
        }
        auto &assembly = controller.m_assembly;
        for (auto &record : load_records)
        {
            switch (record.m_kind)
            {
            case LoadKind::pressure:
                assembly.add_load(std::move(record.m_name), Pressure(std::move(record.m_instance),
                                  std::move(record.m_set), std::move(record.m_parameters)));
                break;
            case LoadKind::body_force:
                assembly.add_load(std::move(record.m_name), BodyForce(std::move(record.m_instance),
                                  std::move(record.m_set), std::move(record.m_parameters)));
                break;
            case LoadKind::concentrated_force:
                assembly.add_load(std::move(record.m_name), ConcentrateForce(record.m_reference, std::move(record.m_parameters)));
                break;
            case LoadKind::moment:
                assembly.add_load(std::move(record.m_name), Moment(record.m_reference, std::move(record.m_parameters)));
                break;
            case LoadKind::penalty_dof:
                if (record.m_reference >= 0)
                    assembly.add_load(std::move(record.m_name), PenaltyDoF(record.m_reference, record.m_local_dof,
                                      std::move(record.m_parameters)));
                else
                    assembly.add_load(std::move(record.m_name), PenaltyDoF(std::move(record.m_instance), record.m_local_dof,
                                      std::move(record.m_parameters)));
                break;
            case LoadKind::spring_rp_rp:
                assembly.add_load(std::move(record.m_name), Spring(record.m_reference, record.m_second_reference,
                                  std::move(record.m_parameters)));
                break;
            case LoadKind::spring_rp_point:
                assembly.add_load(std::move(record.m_name), Spring(record.m_reference, std::move(record.m_parameters)));
                break;
            }
        }
        return controller;
    }
} // namespace torchfea
