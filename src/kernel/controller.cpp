#include "controller.h"
#include "bindings/mesh_builder.h"
#include "model/assembly.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/elements/reference_cell.h"
#include "source.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>
namespace torchfea
{
    namespace
    {
        constexpr std::array<std::string_view, 11> load_classes{
            "Pressure", "BodyForce", "Concentrate_Force", "Moment", "Penalty_DoF", "Spring_RP_RP", "Spring_RP_Point",
            "SingleDoFJoint", "SphericalJoint", "Contact", "ContactSelf"
        };

        /// Converts a persistent object field to a value in the native model archive.
        /// @param[in] field Scalar, shape vector or numeric tensor returned by the object.
        /// @return JSON value encoded as part of the model fields.
        nlohmann::json encode_field(const Serializable::Field &field)
        {
            return std::visit([](const auto &p_value) -> nlohmann::json {
                using Value = std::decay_t<decltype(p_value)>;
                if constexpr (std::is_same_v<Value, at::Tensor>)
                {
                    const at::Tensor values = p_value.cpu().contiguous();
                    const std::span scalars(values.const_data_ptr<double>(), values.numel());
                    return std::vector<double>(scalars.begin(), scalars.end());
                }
                else if constexpr (std::is_same_v<Value, std::monostate>)
                    return nullptr;
                else if constexpr (std::is_same_v<Value, Serializable::Flags> ||
                                   std::is_same_v<Value, Serializable::NamedTensors>)
                    throw std::logic_error("Work conditions belong to a result archive");
                else
                    return p_value;
            }, field);
        }
    } // namespace

    FEAController FEAController::from_inp(FEA_INP p_input)
    {
        return std::move(p_input).to_controller();
    }
    AssemblyAnalysis FEAController::initialize() const
    {
        return assembly.initialize_analysis();
    }
    StaticResult FEAController::solve(std::optional<std::reference_wrapper<std::ostream>> p_log,
                                      const Vector &p_initial) const
    {
        auto initialized_solver = solver;
        initialized_solver.initialize(assembly);
        return initialized_solver.solve(p_initial, p_log);
    }

    void FEAController::save_model(const std::filesystem::path &p_path, bool p_include_source,
                                   const std::optional<ArchiveRecordInput> &p_record) const
    {
        std::ostringstream output_stream;
        output_stream << std::setprecision(17) << "solver " << solver.tol_error << ' '
                      << solver.maximum_iteration << '\n';
        const auto &controls = solver.m_continuation;
        output_stream << "continuation " << controls.m_initial << ' ' << controls.m_maximum << ' '
                      << controls.m_minimum << ' ' << controls.m_cutback << ' ' << controls.m_growth << ' '
                      << controls.m_max_cutbacks << '\n';
        for (const auto &name : assembly.m_disabled_instances)
            output_stream << "disabled_instance " << std::quoted(name) << '\n';
        for (const auto &[name, nodes] : assembly.m_node_set_changes)
        {
            output_stream << "node_set " << std::quoted(name) << ' '
                          << (nodes ? static_cast<int64_t>(nodes->size()) : -1);
            if (nodes)
                for (auto row : *nodes)
                    output_stream << ' ' << row;
            output_stream << '\n';
        }
        for (const auto &[type, regions] : assembly.m_material_overrides)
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
        auto loads = nlohmann::json::array();
        for (const auto &entry : assembly.m_loads)
        {
            const auto &load = entry.object();
            auto attributes = nlohmann::json::object();
            for (const auto &[name, value] : load._serialize())
                attributes[name] = encode_field(value);
            loads.push_back({entry.m_name, load_classes.at(static_cast<size_t>(load.kind())), std::move(attributes)});
        }
        auto boundarys = nlohmann::json::array();
        for (const auto &[name, boundary] : assembly.m_boundaries)
        {
            auto attributes = nlohmann::json::object();
            for (const auto &[field, value] : boundary->_serialize())
                attributes[field] = encode_field(value);
            boundarys.push_back({name, std::move(attributes)});
        }
        for (const auto &reference : assembly.m_reference_points)
        {
            output_stream << "rp " << reference.node[0] << ' ' << reference.node[1] << ' '
                          << reference.node[2] << ' ' << std::quoted(reference.m_name) << '\n';
        }
        for (const auto &couple : assembly.m_constraints)
        {
            output_stream << "couple " << std::quoted(couple.instance_name) << ' '
                          << std::quoted(couple.set_nodes_name) << ' ' << couple.m_reference_point << ' '
                          << std::quoted(couple.m_name) << '\n';
        }
        Archive::Fields fields{{"input", Archive::encode_bytes(m_input.m_text)},
                               {"setup", Archive::encode_bytes(output_stream.str())},
                               {"_loads", Archive::encode_bytes(loads.dump())},
                               {"_boundarys", Archive::encode_bytes(boundarys.dump())}};
        if (m_input.m_text.empty())
            fields["mesh_layout"] = Archive::encode_bytes(MeshBuilder::encode_layout(*assembly.m_placed_mesh));
        const auto &nodes = assembly.m_placed_mesh->m_nodes;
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
            controller.assembly.m_placed_mesh = std::make_shared<PlacedMesh>(
                MeshBuilder::decode_layout(archive.read_bytes("mesh_layout"), archive.read_array<Point>("nodes")));
        else
            controller = FEAController::from_inp({archive.read_bytes("input")});
        if (!placed && archive.contains("nodes"))
        {
            auto nodes = archive.read_array<Point>("nodes");
            auto &assembly = controller.assembly;
            if (nodes.size() != assembly.m_placed_mesh->m_nodes.size())
                throw std::runtime_error("Archived reference nodes do not match the mesh");
            auto part = std::make_shared<PlacedMesh>(*assembly.m_placed_mesh);
            part->m_nodes = std::move(nodes);
            assembly.m_placed_mesh = std::move(part);
        }
        std::istringstream input_stream(archive.read_bytes("setup"));
        for (std::string key; input_stream >> key;)
        {
            if (key == "solver")
            {
                input_stream >> controller.solver.tol_error >> controller.solver.maximum_iteration;
            }
            else if (key == "continuation")
            {
                auto &c = controller.solver.m_continuation;
                input_stream >> c.m_initial >> c.m_maximum >> c.m_minimum >> c.m_cutback >> c.m_growth >>
                    c.m_max_cutbacks;
                c.validate();
            }
            else if (key == "disabled_instance")
            {
                std::string name;
                if (!(input_stream >> std::quoted(name)))
                    throw std::invalid_argument("Invalid archived instance");
                controller.assembly.m_disabled_instances.emplace(std::move(name));
            }
            else if (key == "node_set")
            {
                std::string name;
                int64_t count;
                if (!(input_stream >> std::quoted(name) >> count) || count < -1)
                    throw std::runtime_error("Invalid archived node set");
                auto &assembly = controller.assembly;
                std::optional<std::vector<int>> rows;
                if (count >= 0)
                    rows.emplace();
                for (int64_t i = 0; i < count; ++i)
                {
                    int row;
                    if (!(input_stream >> row) || row < 0 ||
                        static_cast<size_t>(row) >= assembly.m_placed_mesh->m_nodes.size())
                        throw std::runtime_error("Invalid archived node row");
                    rows->push_back(row);
                }
                assembly.m_node_set_changes[name] = std::move(rows);
            }
            else if (key == "material_block" || key == "material_region")
            {
                std::string type;
                input_stream >> std::quoted(type);
                const auto &part = *controller.assembly.m_placed_mesh;
                const auto cell_count = part.m_cells.at(type).size() / reference_cell(part.block_type(type)).m_coefficients.size();
                auto &regions = controller.assembly.m_material_overrides[type];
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
            else if (key == "rp")
            {
                ReferencePoint reference;
                for (auto &coordinate : reference.node)
                {
                    input_stream >> coordinate;
                }
                std::string suffix;
                std::getline(input_stream, suffix);
                std::istringstream(suffix) >> std::quoted(reference.m_name);
                controller.assembly.m_reference_points.push_back(reference);
            }
            else if (key == "couple")
            {
                Couple couple;
                input_stream >> std::quoted(couple.instance_name) >> std::quoted(couple.set_nodes_name) >>
                    couple.m_reference_point;
                std::string suffix;
                std::getline(input_stream, suffix);
                std::istringstream(suffix) >> std::quoted(couple.m_name);
                controller.assembly.m_constraints.push_back(couple);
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
        auto &assembly = controller.assembly;
        const auto boundarys = nlohmann::json::parse(archive.read_bytes("_boundarys"));
        for (const auto &record : boundarys)
        {
            const auto name = record.at(0).get<std::string>();
            const auto &attributes = record.at(1);
            auto indexDoF = attributes.at("indexDoF").get<std::vector<int64_t>>();
            if (attributes.contains("reference_index"))
                assembly.m_boundaries.emplace_back(
                    name,
                    std::make_shared<Boundary_Condition_RP>(attributes.at("reference_index").get<int64_t>(),
                                                            std::move(indexDoF)));
            else if (attributes.contains("rp_name"))
                assembly.m_boundaries.emplace_back(
                    name,
                    std::make_shared<Boundary_Condition_RP>(attributes.at("rp_name").get<std::string>(),
                                                            std::move(indexDoF)));
            else
                assembly.m_boundaries.emplace_back(
                    name,
                    std::make_shared<Boundary_Condition>(attributes.at("instance_name").get<std::string>(),
                                                         attributes.at("set_nodes_name").get<std::string>(),
                                                         std::move(indexDoF)));
        }
        if (!archive.contains("_loads"))
            return controller;

        const auto loads = nlohmann::json::parse(archive.read_bytes("_loads"));
        for (const auto &record : loads)
        {
            const auto name = record.at(0).get<std::string>();
            const auto type = record.at(1).get<std::string>();
            const auto &attributes = record.at(2);
            const auto position = std::ranges::find(load_classes, type);
            if (position == load_classes.end())
                throw std::invalid_argument("Unknown archived load " + type);
            const auto kind = static_cast<LoadKind>(position - load_classes.begin());
            const auto values = attributes.at("_parameters").get<std::vector<double>>();
            auto parameters = at::tensor(values, at::kDouble);
            const int reference = attributes.value("reference_index", -1);
            switch (kind)
            {
            case LoadKind::pressure:
                assembly.add_load(name, Pressure(attributes.at("instance_name").get<std::string>(),
                                                 attributes.at("surface_set").get<std::string>(),
                                                 std::move(parameters)));
                break;
            case LoadKind::body_force:
                assembly.add_load(name, BodyForce(attributes.at("_instance_name").get<std::string>(),
                                                 attributes.at("_element_name").get<std::string>(),
                                                 std::move(parameters)));
                break;
            case LoadKind::concentrated_force:
                assembly.add_load(name, Concentrate_Force(reference, std::move(parameters)));
                break;
            case LoadKind::moment:
                assembly.add_load(name, Moment(reference, std::move(parameters)));
                break;
            case LoadKind::penalty_dof:
            {
                const auto s = attributes.at("s").get<int64_t>();
                if (reference >= 0)
                    assembly.add_load(name, Penalty_DoF(reference, s, std::move(parameters)));
                else
                    assembly.add_load(name, Penalty_DoF(attributes.at("obj_name").get<std::string>(), s,
                                                       std::move(parameters)));
                break;
            }
            case LoadKind::spring_rp_rp:
                assembly.add_load(name, Spring_RP_RP(reference, attributes.at("second_reference_index").get<int>(),
                                                     std::move(parameters)));
                break;
            case LoadKind::spring_rp_point:
                assembly.add_load(name, Spring_RP_Point(reference, std::move(parameters)));
                break;
            case LoadKind::single_dof_joint:
                assembly.add_load(name, SingleDoFJoint(reference, attributes.at("second_reference_index").get<int>(),
                                                       std::move(parameters)));
                break;
            case LoadKind::spherical_joint:
                assembly.add_load(name, SphericalJoint(reference, attributes.at("second_reference_index").get<int>(),
                                                       std::move(parameters)));
                break;
            case LoadKind::contact:
                assembly.add_load(name, Contact(attributes.at("instance_name1").get<std::string>(),
                                                attributes.at("instance_name2").get<std::string>(),
                                                attributes.at("surface_name1").get<std::string>(),
                                                attributes.at("surface_name2").get<std::string>(),
                                                std::move(parameters), attributes.at("mesh_size").get<double>(),
                                                attributes.at("pair_batch_size").get<int64_t>()));
                break;
            case LoadKind::contact_self:
                assembly.add_load(name, ContactSelf(attributes.at("instance_name1").get<std::string>(),
                                                    attributes.at("surface_name1").get<std::string>(),
                                                    attributes.at("_ignore_min_normal").get<double>(),
                                                    attributes.at("_ignore_max_normal").get<double>(),
                                                    attributes.at("_initial_detact_ratio").get<double>(),
                                                    std::move(parameters), attributes.at("mesh_size").get<double>(),
                                                    attributes.at("pair_batch_size").get<int64_t>()));
                break;
            }
        }
        return controller;
    }
} // namespace torchfea
