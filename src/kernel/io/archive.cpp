#include "io/archive.h"
#include "model/assembly/mesh_builder.h"
#include "model/elements/reference_cell.h"
#include "controller.h"
#include "source.hpp"
#include <zip.h>
#include <nlohmann/json.hpp>
#include <bit>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <span>
#include <type_traits>
#include <sstream>
#include <stdexcept>

namespace torchfea
{
    namespace
    {
        using Fields = std::map<std::string, std::string>;
        /// Encodes a NumPy array with a version-one header.
        /// @param[in] p_dtype NumPy descriptor including byte order.
        /// @param[in] p_shape Shape tuple contents, in row-major order.
        /// @param[in] p_bytes Raw array payload.
        /// @return Encoded NPY record.
        std::string npy(std::string_view p_dtype, std::string p_shape, std::string_view p_bytes)
        {
            std::string header = "{'descr': '" + std::string(p_dtype) +
                                 "', 'fortran_order': False, 'shape': (" + p_shape + "), }";
            header.append((64 - (11 + header.size()) % 64) % 64, ' ');
            header += '\n';
            std::string result = "\x93NUMPY\x01";
            result.push_back(0);
            result.push_back(static_cast<char>(header.size() % 256));
            result.push_back(static_cast<char>(header.size() / 256));
            result.reserve(result.size() + header.size() + p_bytes.size());
            result.append(header);
            result.append(p_bytes);
            return result;
        }
        /// Encodes a byte array without Python object serialization.
        /// @param[in] p_data Contiguous values in storage order.
        /// @return Encoded NPY record.
        std::string byte_array(std::string_view p_data)
        {
            return npy("|u1", std::to_string(p_data.size()) + ",", p_data);
        }
        /// Encodes contiguous double or Cartesian point storage.
        /// @param[in] p_data Contiguous values in storage order.
        /// @param[in] p_shape Shape tuple contents, in row-major order.
        /// @return Encoded NPY record.
        template <class Value> std::string doubles(std::span<const Value> p_data, std::string p_shape)
        {
            const std::string_view dtype = std::endian::native == std::endian::little ? "<f8" : ">f8";
            return npy(dtype, std::move(p_shape),
                       p_data.empty() ? std::string_view{}
                                      : std::string_view(reinterpret_cast<const char *>(p_data.data()),
                                                         p_data.size_bytes()));
        }
        /// Encodes the versioned descriptor and its raw arrays as portable NPZ fields.
        /// @param[in,out] p_fields Entries to publish in this archive.
        /// @param[in] p_record Caller-owned definition tree and numerical arrays.
        void add_record(Fields &p_fields, const ArchiveRecordInput &p_record)
        {
            const auto root = nlohmann::json::parse(p_record.m_document);
            const nlohmann::json manifest{
                {"version", 1}, {"buffer_count", p_record.m_arrays.size()}, {"root", root}};
            p_fields.emplace("torchfea/record", byte_array(manifest.dump()));
            for (size_t i = 0; i < p_record.m_arrays.size(); ++i)
            {
                const auto &array = p_record.m_arrays[i];
                if (!array.data && array.count)
                    throw std::invalid_argument("Null archive array buffer");
                const auto bytes =
                    array.count ? std::string_view(reinterpret_cast<const char *>(array.data), array.count)
                                : std::string_view{};
                p_fields.emplace("torchfea/buffer_" + std::to_string(i), byte_array(bytes));
            }
        }
        /// Writes named arrays and commits the ZIP archive.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @param[in,out] p_fields Mapping of array names to NPY records.
        /// @param[in] p_record Optional metadata saved in the same libzip transaction.
        void save(const std::filesystem::path &p_path, Fields &p_fields, const ArchiveRecordInput *p_record)
        {
            if (p_record)
                add_record(p_fields, *p_record);
            std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
                zip_open(p_path.string().c_str(), ZIP_CREATE | ZIP_TRUNCATE, nullptr), zip_discard);
            if (!archive)
            {
                throw std::runtime_error("Cannot create " + p_path.string());
            }
            for (const auto &[name, bytes] : p_fields)
            {
                std::unique_ptr<zip_source_t, decltype(&zip_source_free)> source(
                    zip_source_buffer(archive.get(), bytes.data(), bytes.size(), 0), zip_source_free);
                if (!source || zip_file_add(archive.get(), (name + ".npy").c_str(), source.get(), 0) < 0)
                {
                    throw std::runtime_error(zip_strerror(archive.get()));
                }
                source.release(); // libzip owns the successfully appended entry.
            }
            if (zip_close(archive.get()) < 0)
            {
                throw std::runtime_error(zip_strerror(archive.get()));
            }
            archive.release(); // zip_close released the archive.
        }
        /// Reads the byte payload from a model input entry.
        ///
        /// @param[in] p_archive Open model archive borrowed for this read.
        /// @param[in] p_name Name of the archive entry.
        /// @param[in] p_header Keyword or file header being decoded.
        /// @return UTF-8 archive payload.
        std::string read_bytes(zip_t &p_archive, const std::string &p_name, std::string *p_header = nullptr)
        {
            zip_stat_t stat;
            if (zip_stat(&p_archive, p_name.c_str(), 0, &stat) < 0)
            {
                throw std::runtime_error(std::string("Missing ") + p_name);
            }
            std::unique_ptr<zip_file_t, decltype(&zip_fclose)> file(zip_fopen(&p_archive, p_name.c_str(), 0),
                                                                    zip_fclose);
            if (!file)
            {
                throw std::runtime_error(zip_strerror(&p_archive));
            }
            auto read = [&](char *destination, size_t length) {
                while (length)
                {
                    const auto got = zip_fread(file.get(), destination, length);
                    if (got <= 0)
                        throw std::runtime_error("Truncated NPZ field: " + p_name);
                    destination += got;
                    length -= static_cast<size_t>(got);
                }
            };
            std::array<char, 8> prefix;
            read(prefix.data(), prefix.size());
            if (std::string_view(prefix.data(), 6) != "\x93NUMPY" || prefix[6] < 1 || prefix[6] > 3 ||
                prefix[7] != 0)
                throw std::runtime_error("Invalid NPY header in " + p_name);
            const size_t width = prefix[6] == 1 ? 2 : 4;
            std::array<uint8_t, 4> encoded{};
            read(reinterpret_cast<char *>(encoded.data()), width);
            uint32_t length = 0;
            for (size_t i = 0; i < width; ++i)
                length |= uint32_t(encoded[i]) << (8 * i);
            const uint64_t offset = prefix.size() + width + static_cast<uint64_t>(length);
            if (offset > stat.size || stat.size - offset > std::string{}.max_size())
                throw std::runtime_error("Invalid NPY field size: " + p_name);
            std::string header(length, '\0');
            read(header.data(), header.size());
            if (p_header)
                *p_header = std::move(header);
            std::string bytes(static_cast<size_t>(stat.size - offset), '\0');
            read(bytes.data(), bytes.size());
            return bytes;
        }
        /// Reads a numeric array in the layout emitted by the native result writer.
        ///
        /// @param[in,out] p_archive Archive.
        /// @param[in] p_name Name.
        /// @param[in] p_scalar Scalar.
        /// @return Numeric array in the layout emitted by the native result writer.
        template <class Value>
        std::vector<Value> read_values(zip_t &p_archive, const std::string &p_name, bool p_scalar = false)
        {
            std::string header;
            const auto bytes = read_bytes(p_archive, p_name + ".npy", &header);
            const size_t count = bytes.size() / sizeof(Value);
            const std::string shape =
                p_scalar ? "" : std::to_string(count) + (std::is_same_v<Value, Point> ? ", 3" : ",");
            const std::string dtype = std::string(std::endian::native == std::endian::little ? "<" : ">") +
                                      (std::is_same_v<Value, int32_t> ? "i4" : "f8");
            if (bytes.size() % sizeof(Value) || (p_scalar && count != 1) ||
                header.find("'descr': '" + dtype + "'") == std::string::npos ||
                header.find("'fortran_order': False") == std::string::npos ||
                header.find("'shape': (" + shape + ")") == std::string::npos)
            {
                throw std::runtime_error("Invalid native result array: " + p_name);
            }
            std::vector<Value> values(count);
            if (count)
            {
                std::memcpy(values.data(), bytes.data(), bytes.size());
            }
            return values;
        }
    } // namespace
    void write_archive_record(const std::filesystem::path &p_path, const ArchiveRecordInput &p_record)
    {
        Fields fields;
        save(p_path, fields, &p_record);
    }

    std::vector<std::string> read_archive_record(const std::filesystem::path &p_path)
    {
        std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
            zip_open(p_path.string().c_str(), ZIP_RDONLY, nullptr), zip_discard);
        if (!archive)
            throw std::runtime_error("Cannot open " + p_path.string());
        if (zip_name_locate(archive.get(), "torchfea/record.npy", 0) < 0)
            return {};
        const auto manifest = nlohmann::json::parse(read_bytes(*archive, "torchfea/record.npy"));
        if (manifest.at("version") != 1)
            throw std::invalid_argument("Unsupported TorchFEA archive record version");
        const auto count = manifest.at("buffer_count").get<size_t>();
        if (count >= static_cast<size_t>(zip_get_num_entries(archive.get(), 0)))
            throw std::invalid_argument("Incomplete TorchFEA archive record");
        std::vector<std::string> fields{manifest.at("root").dump()};
        fields.reserve(count + 1);
        for (size_t i = 0; i < count; ++i)
            fields.push_back(read_bytes(*archive, "torchfea/buffer_" + std::to_string(i) + ".npy"));
        return fields;
    }

    std::optional<std::string> archive_source(const std::filesystem::path &p_path)
    {
        std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
            zip_open(p_path.string().c_str(), ZIP_RDONLY, nullptr), zip_discard);
        if (!archive)
            throw std::runtime_error("Cannot open " + p_path.string());
        if (zip_name_locate(archive.get(), "source_code.npy", 0) < 0)
            return {};
        std::string header;
        auto bytes = read_bytes(*archive, "source_code.npy", &header);
        if (header.find("'descr': '|u1'") == std::string::npos)
            return {};
        return bytes;
    }

    void save_model_archive(const FEAController &p_model, const std::filesystem::path &p_path,
                            bool p_include_source, const ArchiveRecordInput *p_record)
    {
        std::ostringstream output_stream;
        output_stream << std::setprecision(17) << "solver " << p_model.m_solver.m_tolerance << ' '
                      << p_model.m_solver.m_max_iterations << '\n';
        const auto &controls = p_model.m_solver.m_continuation;
        output_stream << "continuation " << controls.m_initial << ' ' << controls.m_maximum << ' '
                      << controls.m_minimum << ' ' << controls.m_cutback << ' ' << controls.m_growth << ' '
                      << controls.m_max_cutbacks << '\n';
        for (const auto &name : p_model.m_assembly.m_disabled_instances)
            output_stream << "disabled_instance " << std::quoted(name) << '\n';
        for (const auto &[name, nodes] : p_model.m_assembly.m_instance.m_node_set_changes)
        {
            output_stream << "node_set " << std::quoted(name) << ' '
                          << (nodes ? static_cast<int64_t>(nodes->size()) : -1);
            if (nodes)
                for (auto row : *nodes)
                    output_stream << ' ' << row;
            output_stream << '\n';
        }
        for (const auto &[type, regions] : p_model.m_assembly.m_material_overrides)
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
        for (const auto &load : p_model.m_assembly.m_loads)
        {
            output_stream << "load " << static_cast<int>(load.m_kind) << ' ' << std::quoted(load.m_instance)
                          << ' ' << std::quoted(load.m_set) << ' ' << load.m_reference << ' '
                          << std::quoted(load.m_name);
            for (double value : load.values())
                output_stream << ' ' << value;
            output_stream << '\n';
        }
        for (auto &boundary : p_model.m_assembly.m_boundaries)
        {
            output_stream << "boundary " << std::quoted(boundary.m_instance) << ' '
                          << std::quoted(boundary.m_node_set) << ' ' << std::quoted(boundary.m_name) << ' '
                          << boundary.m_axes << ' ' << boundary.m_reference << '\n';
        }
        for (auto &reference : p_model.m_assembly.m_reference_points)
        {
            output_stream << "rp " << reference.m_location[0] << ' ' << reference.m_location[1] << ' '
                          << reference.m_location[2] << ' ' << std::quoted(reference.m_name) << '\n';
        }
        for (auto &couple : p_model.m_assembly.m_constraints)
        {
            output_stream << "couple " << std::quoted(couple.m_instance) << ' '
                          << std::quoted(couple.m_node_set) << ' ' << couple.m_reference_point << ' '
                          << std::quoted(couple.m_name) << '\n';
        }
        Fields fields{{"input", byte_array(p_model.m_input.m_text)},
                      {"setup", byte_array(output_stream.str())}};
        if (p_model.m_input.m_text.empty())
            fields["mesh_layout"] = byte_array(MeshBuilder::encode_layout(*p_model.m_assembly.m_instance.m_part));
        const auto &nodes = p_model.m_assembly.m_instance.m_part->m_nodes;
        fields["nodes"] = doubles(std::span(nodes), std::to_string(nodes.size()) + ", 3");
        if (p_include_source)
        {
            fields["source_code"] = byte_array(kernel_source());
        }
        save(p_path, fields, p_record);
    }
    FEAController load_model_archive(const std::filesystem::path &p_path)
    {
        std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
            zip_open(p_path.string().c_str(), ZIP_RDONLY, nullptr), zip_discard);
        if (!archive)
        {
            throw std::runtime_error("Cannot open " + p_path.string());
        }
        FEAController controller;
        const bool placed = zip_name_locate(archive.get(), "mesh_layout.npy", 0) >= 0;
        if (placed)
            controller.m_assembly.m_instance.m_part = std::make_shared<Part>(
                MeshBuilder::decode_layout(read_bytes(*archive, "mesh_layout.npy"), read_values<Point>(*archive, "nodes")));
        else
            controller = FEAController::from_inp({read_bytes(*archive, "input.npy")});
        if (!placed && zip_name_locate(archive.get(), "nodes.npy", 0) >= 0)
        {
            auto nodes = read_values<Point>(*archive, "nodes");
            auto &instance = controller.m_assembly.m_instance;
            if (nodes.size() != instance.m_part->m_nodes.size())
                throw std::runtime_error("Archived reference nodes do not match the mesh");
            auto part = std::make_shared<Part>(*instance.m_part);
            part->m_nodes = std::move(nodes);
            instance.m_part = std::move(part);
        }
        std::istringstream input_stream(read_bytes(*archive, "setup.npy"));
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
                    kind < 0 || kind > 3)
                    throw std::runtime_error("Invalid archived load kind");
                load.m_kind = static_cast<LoadKind>(kind);
                std::vector<double> values(kind == 0 ? 1 : 3);
                for (auto &value : values)
                    input_stream >> value;
                load.m_parameters = at::tensor(values, at::kDouble);
                controller.m_assembly.m_loads.push_back(std::move(load));
            }
            else if (key == "pressure")
            {
                Load load{.m_kind = LoadKind::pressure};
                double value = 0.0;
                input_stream >> std::quoted(load.m_instance) >> std::quoted(load.m_set) >>
                    value >> std::quoted(load.m_name);
                load.m_parameters = at::tensor({value}, at::kDouble);
                controller.m_assembly.add_load(std::move(load));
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
        auto loads = std::move(controller.m_assembly.m_loads);
        controller.m_assembly.m_loads.clear();
        for (auto &load : loads)
            controller.m_assembly.add_load(std::move(load));
        return controller;
    }
    StaticResult load_result_archive(const std::filesystem::path &p_path)
    {
        std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
            zip_open(p_path.string().c_str(), ZIP_RDONLY, nullptr), zip_discard);
        if (!archive)
        {
            throw std::runtime_error("Cannot open " + p_path.string());
        }
        StaticResult result{};
        result.m_generalized_coordinates = read_values<double>(*archive, "GC");
        result.m_displacement = read_values<Point>(*archive, "displacement");
        result.m_work_conditions.m_load_values = read_values<double>(*archive, "pressures");
        if (zip_name_locate(archive.get(), "load_names.npy", 0) >= 0)
        {
            std::istringstream names(read_bytes(*archive, "load_names.npy"));
            for (std::string name; names >> std::quoted(name);)
                result.m_work_conditions.m_load_names.push_back(name);
            if (result.m_work_conditions.m_load_names.size() != result.m_work_conditions.m_load_values.size())
                throw std::runtime_error("Invalid archived load names");
        }
        result.m_energy = read_values<double>(*archive, "energy", true).front();
        result.m_residual = read_values<double>(*archive, "residual", true).front();
        result.m_total_time = read_values<double>(*archive, "total_time", true).front();
        const auto converged = read_bytes(*archive, "converged.npy");
        if (result.m_displacement.empty() || result.m_generalized_coordinates.empty() ||
            (converged != std::string(1, 1) && converged != std::string(1, 0)))
            throw std::runtime_error("Invalid native static result");
        result.m_converged = converged[0] != 0;
        if (zip_name_locate(archive.get(), "load_factor.npy", 0) >= 0)
            result.m_load_factor = read_values<double>(*archive, "load_factor", true).front();
        for (size_t i = 0; i < result.m_time_items.size(); ++i)
        {
            const auto name = "timing_" + std::to_string(i);
            if (zip_name_locate(archive.get(), (name + ".npy").c_str(), 0) >= 0)
                result.m_time_items[i] = read_values<double>(*archive, name.c_str());
        }
        result.m_iterations = -1; // Earlier archives omitted the iteration count.
        if (zip_name_locate(archive.get(), "iterations.npy", 0) >= 0)
        {
            result.m_iterations = read_values<int32_t>(*archive, "iterations", true).front();
        }
        return result;
    }
    void save_result_archive(const StaticResult &p_result, const std::filesystem::path &p_path,
                             const ArchiveRecordInput *p_record)
    {
        const int32_t iterations = p_result.m_iterations;
        Fields fields{
            {"GC", doubles(std::span(p_result.m_generalized_coordinates),
                           std::to_string(p_result.m_generalized_coordinates.size()) + ",")},
            {"displacement", doubles(std::span(p_result.m_displacement),
                                     std::to_string(p_result.m_displacement.size()) + ", 3")},
            {"iterations",
             npy(std::endian::native == std::endian::little ? "<i4" : ">i4", "",
                 std::string_view(reinterpret_cast<const char *>(&iterations), sizeof(iterations)))},
            {"energy", doubles(std::span<const double>(std::array{p_result.m_energy}), "")},
            {"residual", doubles(std::span<const double>(std::array{p_result.m_residual}), "")},
            {"pressures", doubles(std::span(p_result.m_work_conditions.m_load_values),
                                  std::to_string(p_result.m_work_conditions.m_load_values.size()) + ",")},
            {"total_time", doubles(std::span<const double>(std::array{p_result.m_total_time}), "")},
            {"load_factor", doubles(std::span<const double>(std::array{p_result.m_load_factor}), "")},
            {"converged", npy("|b1", "", std::string(1, p_result.m_converged))}};
        for (size_t i = 0; i < p_result.m_time_items.size(); ++i)
        {
            const auto &values = p_result.m_time_items[i];
            fields["timing_" + std::to_string(i)] =
                doubles(std::span(values), std::to_string(values.size()) + ",");
        }
        if (!p_result.m_work_conditions.m_load_names.empty())
        {
            std::ostringstream names;
            for (const auto &name : p_result.m_work_conditions.m_load_names)
                names << std::quoted(name) << '\n';
            fields["load_names"] = byte_array(names.str());
        }
        torchfea::save(p_path, fields, p_record);
    }
} // namespace torchfea
