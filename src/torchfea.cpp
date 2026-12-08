#include "torchfea.h"
#include "bindings/definition_initialization.h"
#include "bindings/c_api.h"
#include "bindings/tensor_assembly.h"
#include "controller.h"
#include "model_hash.h"
#include "bindings/mesh_builder.h"
#include "model/elements/reference_cell.h"
#include "utils/logger.h"
#include "io/archive.h"
#include "inp.h"
#include "io/inp_document.h"
#include "io/inp_views.h"
#include "model/assembly.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/moment.h"
#include "model/loads/pressure.h"
#include <torch/csrc/autograd/autograd.h>
#include <ATen/DynamicLibrary.h>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <shared_mutex>
using namespace torchfea;
struct torchfea_model
{
    FEAController m_model;
    std::shared_ptr<const std::string> m_original_input; ///< Source bytes retained for the public provenance query.
    mutable std::shared_mutex m_mutex;

    /// Borrows the retained source text for the lifetime of the handle.
    /// @return Imported source text or an empty view.
    std::string_view original_input() const
    {
        return this->m_original_input ? std::string_view(*this->m_original_input) : std::string_view{};
    }

    /// Packs optional provenance retained by the C interface.
    /// @return Additional encoded model archive entries.
    Archive::Fields archive_metadata() const
    {
        if (const auto input = this->original_input(); !input.empty())
            return {{"input", Archive::encode_bytes(input)}};
        return {};
    }
};
struct torchfea_result
{
    StaticResult m_result;
};
struct torchfea_archive_record
{
    std::vector<std::string> m_fields;
};
struct torchfea_graph
{
    std::vector<Tensor> m_inputs;
    Tensor m_output;
};
namespace
{
    thread_local std::array<char, 1024> last_error{};
    /// Checks a caller-supplied handle, size or value.
    /// @param[in] p_valid Whether the call can proceed.
    /// @throws std::invalid_argument On invalid input.
    void require(bool p_valid)
    {
        if (!p_valid)
        {
            throw std::invalid_argument("Invalid TorchFEA handle, name, buffer or argument");
        }
    }
    /// Copies a document response into an owned C buffer released by torchfea_library_free_bytes.
    /// @param[in] p_value Complete output bytes.
    /// @param[out] p_fields Owned bytes.
    /// @param[out] p_size Output byte count.
    void copy_document_bytes(const std::string &p_value, char **p_fields, size_t *p_size)
    {
        auto bytes = std::make_unique<char[]>(p_value.size());
        std::copy(p_value.begin(), p_value.end(), bytes.get());
        *p_fields = bytes.release();
        *p_size = p_value.size();
    }
    /// Converts a borrowed UTF-8 filename into a platform path.
    /// @param[in] p_utf8 Null-terminated input.
    /// @return Native path.
    std::filesystem::path native_path(const char *p_utf8)
    {
        return std::filesystem::path(reinterpret_cast<const char8_t *>(p_utf8));
    }
    /// Captures native exceptions at the C ABI boundary.
    /// @param[in] p_call Validates the input and commits its result.
    /// @return A public status code.
    template <class Call> torchfea_status guarded(Call &&p_call) noexcept
    {
        try
        {
            p_call();
            return TORCHFEA_OK;
        }
        catch (const std::exception &error)
        {
            std::snprintf(last_error.data(), last_error.size(), "%s", error.what());
            return dynamic_cast<const std::logic_error *>(&error) ? TORCHFEA_INVALID_ARGUMENT
                                                                  : TORCHFEA_FAILURE;
        }
        catch (...)
        {
            std::snprintf(last_error.data(), last_error.size(), "Unknown native exception");
            return TORCHFEA_FAILURE;
        }
    }
    /// Validates a length-delimited document request and returns native-owned response bytes.
    template <class Operation>
    torchfea_status document_result(const char *p_input, size_t p_length, char **p_output, size_t *p_size,
                                    Operation p_operation)
    {
        return guarded([&] {
            require(p_output && p_size);
            *p_output = nullptr;
            *p_size = 0;
            require(p_input);
            copy_document_bytes(p_operation(std::string_view(p_input, p_length)), p_output, p_size);
        });
    }
} // namespace
torchfea_status torchfea::set_api_error(const char *p_message, torchfea_status p_status)
{
    std::snprintf(last_error.data(), last_error.size(), "%s", p_message);
    return p_status;
}
torchfea_status torchfea_assembly_create(const torchfea_instance_mesh *p_instances, size_t p_count,
                                         const torchfea_mesh_table *p_tables, size_t p_table_count,
                                         torchfea_model **p_out_model)
{
    return guarded([&] {
        require(p_out_model);
        *p_out_model = nullptr;
        require((p_instances || !p_count) && (p_tables || !p_table_count));
        MeshBuilder builder;
        for (const auto &instance : std::span(p_instances, p_count))
        {
            const auto nodes = instance.m_coordinates;
            require(instance.m_name && (nodes.m_data || !nodes.m_count));
            builder.add_instance(instance.m_name, {nodes.m_data, nodes.m_count});
        }
        for (const auto &table : std::span(p_tables, p_table_count))
        {
            require(table.m_name && (table.m_indices || !table.m_count));
            builder.add_table(table.m_instance, table.m_name, table.m_type ? table.m_type : "",
                              {table.m_indices, table.m_count});
        }
        auto model = std::make_unique<torchfea_model>();
        model->m_model.m_assembly.m_placed_mesh = std::make_shared<PlacedMesh>(std::move(builder).finish());
        *p_out_model = model.release();
    });
}
torchfea_status torchfea_assembly_set_instance_enabled(torchfea_model *p_model, const char *p_name, bool p_enabled)
{
    return guarded([&] {
        require(p_model && p_name);
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        const auto &part = *assembly.m_placed_mesh;
        require(part.m_instance_sizes.contains(p_name) || (part.m_instance_sizes.empty() && part.m_name == p_name));
        if (p_enabled)
            assembly.m_disabled_instances.erase(p_name);
        else
            assembly.m_disabled_instances.emplace(p_name);
    });
}
torchfea_status torchfea_model_input_text(const torchfea_model *p_model, const char **p_text, size_t *p_size)
{
    return guarded([&] {
        require(p_model && p_text && p_size);
        std::shared_lock lock(p_model->m_mutex);
        const auto input = p_model->original_input();
        *p_text = input.empty() ? "" : input.data();
        *p_size = input.size();
    });
}
torchfea_status torchfea_assembly_set_block_material(torchfea_model *p_model, const char *p_instance,
                                            const char *p_block, const char *p_region, const char *p_law,
                                            const int32_t *p_rows, size_t p_row_count,
                                            const torchfea_material_parameter *p_parameters, size_t p_count)
{
    return guarded([&] {
        require(p_model && p_instance && p_block && p_region && p_law && p_parameters &&
                (p_rows || !p_row_count));
        std::unique_lock lock(p_model->m_mutex);
        require(material_parameter_count(p_law) == p_count);
        auto &assembly = p_model->m_model.m_assembly;
        const auto &part = *assembly.m_placed_mesh;
        const auto key = part.table_name(p_instance, p_block);
        const auto n =
            part.m_cells.at(key).size() / reference_cell(part.block_type(key)).m_coefficients.size();
        MaterialRegion region;
        region.m_name = p_region;
        region.m_law = p_law;
        region.m_whole_block = !p_rows;
        for (int32_t row : std::span(p_rows, p_row_count))
        {
            require(row >= 0 && static_cast<size_t>(row) < n);
            region.m_rows.push_back(row);
        }
        for (const auto &parameter : std::span(p_parameters, p_count))
        {
            require(parameter.m_rank <= 2 && parameter.m_values.m_data);
            std::vector<int64_t> shape;
            size_t count = 1;
            for (size_t axis = 0; axis < parameter.m_rank; ++axis)
            {
                const size_t extent = parameter.m_shape[axis];
                require(extent && extent <= INT_MAX / count);
                shape.push_back(extent);
                count *= extent;
            }
            require(count == parameter.m_values.m_count);
            region.m_parameters.push_back(
                at::tensor(at::ArrayRef<double>(parameter.m_values.m_data, count), at::kDouble)
                    .reshape(shape));
        }
        auto &regions = assembly.m_material_overrides[key];
        const auto found = std::find_if(regions.begin(), regions.end(),
                                        [&](const auto &p_other) { return p_other.m_name == p_region; });
        if (found == regions.end())
            regions.push_back(std::move(region));
        else
            *found = std::move(region);
        assembly.invalidate_part_material(key);
    });
}
uint32_t torchfea_library_version(void)
{
    return TORCHFEA_ABI_VERSION;
}
const char *torchfea_library_error(void)
{
    return last_error.data();
}
torchfea_status torchfea_logger_enable(int32_t p_level, const char *p_log_path, int32_t p_file_level)
{
    return guarded([&] {
        Logger::instance().configure(p_level, p_log_path ? native_path(p_log_path) : std::filesystem::path{},
                                     p_file_level);
    });
}
void torchfea_logger_disable(void)
{
    Logger::instance().disable();
}
torchfea_status torchfea_logger_log(int32_t p_level, const char *p_name, const char *p_message)
{
    return guarded([&] {
        require(p_name && p_message);
        Logger::instance().write(p_level, p_name, p_message);
    });
}
void torchfea_model_free(torchfea_model *p_model)
{
    delete p_model;
}
void torchfea_result_free(torchfea_result *p_result)
{
    delete p_result;
}
torchfea_status torchfea_model_read_inp(const char *p_path, torchfea_model **p_out_model)
{
    return guarded([&] {
        require(p_out_model);
        *p_out_model = nullptr;
        require(p_path);
        auto document = FEA_INP::read(native_path(p_path));
        auto model = document.to_controller();
        *p_out_model = new torchfea_model{std::move(model),
                                           std::make_shared<const std::string>(std::move(document.m_text))};
    });
}
torchfea_status torchfea_model_read_inp_text(const char *p_text, size_t p_length, torchfea_model **p_out_model)
{
    return guarded([&] {
        require(p_out_model);
        *p_out_model = nullptr;
        require(p_text);
        auto document = FEA_INP{std::string(p_text, p_length)};
        auto model = document.to_controller();
        *p_out_model = new torchfea_model{std::move(model),
                                           std::make_shared<const std::string>(std::move(document.m_text))};
    });
}
torchfea_status torchfea_archive_write_record(const char *p_path, const char *p_document, size_t p_length,
                                              const torchfea_bytes *p_arrays, size_t p_count,
                                              const torchfea_model *p_model, const torchfea_result *p_result,
                                              bool p_include_source)
{
    return guarded([&] {
        require(p_path && p_document && (p_arrays || p_count == 0));
        require(!p_model || !p_result);
        const ArchiveRecordInput record{{p_document, p_length}, {p_arrays, p_count}};
        const auto path = native_path(p_path);
        if (p_model)
        {
            std::shared_lock lock(p_model->m_mutex);
            p_model->m_model.save_model(path, p_include_source, record, p_model->archive_metadata());
        }
        else if (p_result)
            p_result->m_result.save(path, record);
        else
            Archive::write(path, {}, record);
    });
}

torchfea_status torchfea_archive_read_record(const char *p_path, torchfea_archive_record **p_record)
{
    return guarded([&] {
        require(p_record);
        *p_record = nullptr;
        require(p_path);
        auto fields = Archive(native_path(p_path)).read_record();
        if (!fields.empty())
            *p_record = new torchfea_archive_record{std::move(fields)};
    });
}

torchfea_status torchfea_archive_record_view(const torchfea_archive_record *p_record, size_t p_index,
                                             torchfea_bytes *p_view)
{
    return guarded([&] {
        require(p_record && p_view);
        const auto &field = p_record->m_fields.at(p_index);
        *p_view = {reinterpret_cast<const uint8_t *>(field.data()), field.size()};
    });
}

void torchfea_archive_free_record(torchfea_archive_record *p_record)
{
    delete p_record;
}

torchfea_status torchfea_archive_source(const char *p_path, char **p_text, size_t *p_length)
{
    return guarded([&] {
        require(p_text && p_length);
        *p_text = nullptr;
        *p_length = 0;
        require(p_path);
        if (const auto source = Archive(native_path(p_path)).read_source())
            copy_document_bytes(*source, p_text, p_length);
    });
}

torchfea_status torchfea_definition_hash(const char *p_document, size_t p_length,
                                         const torchfea_bytes *p_arrays, size_t p_count, bool p_model,
                                         uint32_t p_hashes[2])
{
    return guarded([&] {
        require(p_document && p_hashes && (p_arrays || !p_count));
        const auto hashes = definition_hash({p_document, p_length}, {p_arrays, p_count}, p_model);
        std::copy(hashes.begin(), hashes.end(), p_hashes);
    });
}
torchfea_status torchfea_inp_classify_line(const char *p_text, size_t p_length, char **p_fields, size_t *p_size)
{
    return document_result(p_text, p_length, p_fields, p_size, classify_inp_line);
}
torchfea_status torchfea_inp_parse_document(const char *p_text, size_t p_length, char **p_fields,
                                            size_t *p_size)
{
    return document_result(p_text, p_length, p_fields, p_size, parse_inp_document);
}
torchfea_status torchfea_inp_format_record(const char *p_record, size_t p_length, int p_mode, char **p_fields,
                                           size_t *p_size)
{
    return document_result(p_record, p_length, p_fields, p_size,
                           [p_mode](auto p_record) { return format_inp_record(p_record, p_mode); });
}
torchfea_status torchfea_inp_views(const char *p_request, size_t p_length, char **p_data, size_t *p_size)
{
    return document_result(p_request, p_length, p_data, p_size, inp_views);
}
torchfea_status torchfea_inp_set_labels(const char *p_request, size_t p_length, char **p_data, size_t *p_size)
{
    return document_result(p_request, p_length, p_data, p_size, inp_set_labels);
}
torchfea_status torchfea_inp_placement(const double *p_translation, const double *p_rotation,
                                       double *p_matrix)
{
    return guarded([&] {
        require(p_matrix);
        inp_placement(p_translation, p_rotation, p_matrix);
    });
}
torchfea_status torchfea_inp_editable_parts(const char *p_text, size_t p_length, char **p_data,
                                            size_t *p_size)
{
    return document_result(p_text, p_length, p_data, p_size,
                           [](auto p_source) { return FEA_INP{std::string(p_source)}.editable_parts(); });
}
torchfea_status torchfea_inp_export_part(const char *p_fields, size_t p_length, char **p_data, size_t *p_size)
{
    return document_result(p_fields, p_length, p_data, p_size, export_inp_part);
}
void torchfea_library_free_bytes(char *p_data)
{
    delete[] p_data;
}
torchfea_status torchfea_inp_records(const char *p_text, size_t p_length, size_t *p_offsets,
                                     size_t p_capacity, size_t *p_count)
{
    return guarded([&] {
        require(p_text && p_count);
        const auto records = inp_records(std::string_view(p_text, p_length));
        *p_count = records.size();
        if (!p_offsets)
        {
            require(p_capacity == 0);
            return;
        }
        require(p_capacity / 3 >= records.size());
        for (const auto &record : records)
            p_offsets = std::copy(record.begin(), record.end(), p_offsets);
    });
}
torchfea_status torchfea_model_load(const char *p_path, torchfea_model **p_out_model)
{
    return guarded([&] {
        require(p_out_model);
        *p_out_model = nullptr;
        require(p_path);
        const Archive archive(native_path(p_path));
        auto model = FEAController::load_model(archive);
        auto source = archive.contains("input")
                          ? std::make_shared<const std::string>(archive.read_bytes("input"))
                          : nullptr;
        *p_out_model = new torchfea_model{std::move(model), std::move(source)};
    });
}
torchfea_status torchfea_assembly_add_pressure(torchfea_model *p_model, const char *p_instance, const char *p_surface,
                                      double p_pressure, const char *p_name)
{
    return guarded([&] {
        require(p_model && p_instance && p_surface);
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        const std::string name = p_name ? p_name : "pressure-" + std::to_string(assembly.m_placed_loads.size() + 1);
        assembly.add_load(name, std::make_shared<Pressure>(p_instance, p_surface, at::tensor({p_pressure}, at::kDouble)));
    });
}
torchfea_status torchfea_assembly_fix_nodes(torchfea_model *p_model, const char *p_instance, const char *p_node_set)
{
    return torchfea_assembly_add_named_boundary(p_model, p_instance, p_node_set, nullptr);
}
torchfea_status torchfea_assembly_add_named_boundary(torchfea_model *p_model, const char *p_instance,
                                            const char *p_node_set, const char *p_name)
{
    return guarded([&] {
        require(p_model && p_instance && p_node_set);
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        assembly.require_node_set(p_instance, p_node_set);
        assembly.m_boundaries.emplace_back(p_name ? p_name : "",
                                            std::make_shared<Boundary_Condition>(p_instance, p_node_set));
    });
}
torchfea_status torchfea_assembly_add_boundary_components(torchfea_model *p_model, const char *p_instance,
                                                 const char *p_node_set, int32_t p_reference, int32_t p_axes,
                                                 const char *p_name)
{
    return guarded([&] {
        require(p_model && p_name && (p_reference >= 0 || (p_instance && p_node_set)));
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        const int component_count = p_reference >= 0 ? 6 : 3;
        require(p_axes >= 0 && p_axes < (1 << component_count));
        std::vector<int64_t> indexDoF;
        for (int axis = 0; axis < component_count; ++axis)
            if (p_axes & (1 << axis))
                indexDoF.push_back(axis);
        if (p_reference >= 0)
        {
            require(static_cast<size_t>(p_reference) < assembly.m_placed_reference_points.size());
            assembly.m_boundaries.emplace_back(
                p_name, std::make_shared<Boundary_Condition_RP>(p_reference, std::move(indexDoF)));
        }
        else
        {
            assembly.require_node_set(p_instance, p_node_set);
            assembly.m_boundaries.emplace_back(
                p_name, std::make_shared<Boundary_Condition>(p_instance, p_node_set, std::move(indexDoF)));
        }
    });
}
torchfea_status torchfea_assembly_add_reference_point(torchfea_model *p_model, double p_x, double p_y, double p_z,
                                             int32_t *p_out_index)
{
    return torchfea_assembly_add_named_reference_point(p_model, p_x, p_y, p_z, nullptr, p_out_index);
}
torchfea_status torchfea_assembly_add_named_reference_point(torchfea_model *p_model, double p_x, double p_y, double p_z,
                                             const char *p_name, int32_t *p_out_index)
{
    return guarded([&] {
        require(p_model && p_out_index);
        std::unique_lock lock(p_model->m_mutex);
        *p_out_index =
            p_model->m_model.m_assembly.add_reference_point({{p_x, p_y, p_z}, p_name ? p_name : ""});
    });
}
torchfea_status torchfea_assembly_couple(torchfea_model *p_model, const char *p_instance, const char *p_node_set,
                                int32_t p_reference)
{
    return torchfea_assembly_add_named_couple(p_model, p_instance, p_node_set, p_reference, nullptr);
}
torchfea_status torchfea_assembly_add_named_couple(torchfea_model *p_model, const char *p_instance,
                                          const char *p_node_set, int32_t p_reference, const char *p_name)
{
    return guarded([&] {
        require(p_model && p_instance && p_node_set);
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_assembly.add_constraint(
            {p_instance, p_node_set, p_reference, p_name ? p_name : ""});
    });
}
torchfea_status torchfea_model_save(const torchfea_model *p_model, const char *p_path)
{
    return torchfea_model_save_with_options(p_model, p_path, true);
}
torchfea_status torchfea_model_save_with_options(const torchfea_model *p_model, const char *p_path,
                                            bool p_include_source)
{
    return guarded([&] {
        require(p_model && p_path);
        std::shared_lock lock(p_model->m_mutex);
        p_model->m_model.save_model(native_path(p_path), p_include_source, std::nullopt, p_model->archive_metadata());
    });
}
torchfea_status torchfea_assembly_mesh_cells(const torchfea_model *p_model, const char *p_type,
                                    const int32_t **p_indices, size_t *p_count, size_t *p_width)
{
    return guarded([&] {
        require(p_model && p_type && p_indices && p_count && p_width);
        std::shared_lock lock(p_model->m_mutex);
        const auto &cells = p_model->m_model.m_assembly.m_placed_mesh->m_cells;
        *p_width = reference_cell(p_type).m_coefficients.size();
        const auto found = cells.find(p_type);
        *p_count = found == cells.end() ? 0 : found->second.size() / *p_width;
        *p_indices = found == cells.end() ? nullptr : found->second.data();
    });
}
torchfea_status torchfea_assembly_get_mesh(const torchfea_model *p_model, const char *p_surface,
                              torchfea_mesh_view *p_out_view)
{
    return guarded([&] {
        require(p_model && p_out_view);
        std::shared_lock lock(p_model->m_mutex);
        auto &part = *p_model->m_model.m_assembly.m_placed_mesh;
        torchfea_mesh_view view{};
        view.m_node_count = part.m_nodes.size();
        view.m_nodes = part.m_nodes.front().data();
        if (const auto tetra = part.m_cells.find("C3D4"); tetra != part.m_cells.end())
        {
            view.m_element_count = tetra->second.size() / 4;
            view.m_elements = tetra->second.data();
        }
        if (p_surface)
        {
            auto &faces = part.m_surfaces.at(p_surface);
            view.m_face_count = faces.size();
            if (!faces.empty())
            {
                view.m_faces = faces.front().data();
            }
        }
        *p_out_view = view;
    });
}
torchfea_status torchfea_static_solver_solve(const torchfea_model *p_model, const double *p_load_parameters, size_t p_count,
                               double p_tolerance, const char *p_log_path, torchfea_result **p_out_result)
{
    return guarded([&] {
        require(p_out_result);
        *p_out_result = nullptr;
        require(p_model);
        FEAController model;
        {
            std::shared_lock lock(p_model->m_mutex);
            model.m_assembly = p_model->m_model.m_assembly.analysis_copy();
            model.m_solver = p_model->m_model.m_solver->clone();
        }
        auto &assembly = model.m_assembly;
        require(p_load_parameters ? p_count == assembly.load_parameter_count() : p_count == 0);
        if (p_load_parameters && p_count)
            assembly.set_load_parameters(at::tensor(at::ArrayRef<double>(p_load_parameters, p_count), at::kDouble));
        model.static_solver().m_tol_error = p_tolerance;
        std::ofstream log;
        if (p_log_path)
        {
            log = Logger::instance().open_iteration_trace(native_path(p_log_path));
        }
        assembly.initialize_placed_mesh();
        auto result = model.m_solver->solve(assembly, {}, p_log_path ? std::optional<std::reference_wrapper<std::ostream>>(log)
                                                                  : std::nullopt);
        if (!result.m_converged)
            throw std::runtime_error("Static equilibrium did not converge");
        *p_out_result = new torchfea_result{std::move(result)};
    });
}
torchfea_status torchfea_static_solver_solve_from(const torchfea_model *p_model, const double *p_initial, size_t p_count,
                                    double p_tolerance, torchfea_result **p_out_result)
{
    return torchfea_static_solver_solve_equilibrium(p_model, p_initial, p_count, &p_tolerance, p_out_result);
}
torchfea_status torchfea_static_solver_solve_equilibrium(const torchfea_model *p_model, const double *p_initial,
                                           size_t p_count, const double *p_tolerance,
                                           torchfea_result **p_out_result)
{
    return guarded([&] {
        require(p_out_result);
        *p_out_result = nullptr;
        require(p_model && (p_initial || !p_count));
        FEAController model;
        {
            std::shared_lock lock(p_model->m_mutex);
            model.m_assembly = p_model->m_model.m_assembly.analysis_copy();
            model.m_solver = p_model->m_model.m_solver->clone();
        }
        if (p_tolerance)
        {
            model.static_solver().m_tol_error = *p_tolerance;
        }
        model.m_assembly.initialize_placed_mesh();
        const auto initial = p_count ? at::tensor(at::ArrayRef<double>(p_initial, p_count), at::kDouble) : Tensor{};
        *p_out_result = new torchfea_result{model.m_solver->solve(model.m_assembly, initial)};
    });
}
torchfea_status torchfea_static_solver_set_continuation(torchfea_model *p_model, const torchfea_continuation *p_options)
{
    return guarded([&] {
        require(p_model && p_options);
        std::unique_lock lock(p_model->m_mutex);
        auto solver = p_model->m_model.static_solver();
        solver.m_initial_increment = p_options->m_initial_increment;
        solver.m_maximum_increment = p_options->m_maximum_increment;
        solver.m_minimum_increment = p_options->m_minimum_increment;
        solver.m_cutback_factor = p_options->m_cutback_factor;
        solver.m_growth_factor = p_options->m_growth_factor;
        solver.m_maximum_cutbacks = p_options->m_maximum_cutbacks;
        solver.validate();
        p_model->m_model.m_solver = solver.clone();
    });
}
torchfea_status torchfea_static_solver_get_continuation(const torchfea_model *p_model, torchfea_continuation *p_options)
{
    return guarded([&] {
        require(p_model && p_options);
        std::shared_lock lock(p_model->m_mutex);
        const auto &controls = p_model->m_model.static_solver();
        *p_options = {controls.m_initial_increment, controls.m_maximum_increment, controls.m_minimum_increment,
                      controls.m_cutback_factor, controls.m_growth_factor,  controls.m_maximum_cutbacks};
    });
}
torchfea_status torchfea_result_convergence(const torchfea_result *p_result, bool *p_converged,
                                            double *p_factor)
{
    return guarded([&] {
        require(p_result && p_converged && p_factor);
        *p_converged = p_result->m_result.m_converged;
        *p_factor = p_result->m_result.m_load_factor;
    });
}
torchfea_status torchfea_result_timings(const torchfea_result *p_result, int32_t p_stage, double *p_out,
                                        size_t p_count, size_t *p_size)
{
    return guarded([&] {
        require(p_result && p_size && p_stage >= 0 && p_stage < 4);
        const auto &times = p_result->m_result.m_time_items.at(std::array{"assemble", "linear", "line_search", "step"}[p_stage]);
        *p_size = times.size();
        require(p_out ? p_count == times.size() : p_count == 0);
        if (p_out)
            std::copy(times.begin(), times.end(), p_out);
    });
}
torchfea_status torchfea_result_get_info(const torchfea_result *p_result, torchfea_result_info *p_out_info)
{
    return guarded([&] {
        require(p_result && p_out_info);
        auto &result = p_result->m_result;
        *p_out_info = {result.m_displacement.size(), result.m_iterations, result.m_energy, result.m_residual};
    });
}
torchfea_status torchfea_result_save(const torchfea_result *p_result, const char *p_path)
{
    return guarded([&] {
        require(p_result && p_path);
        p_result->m_result.save(native_path(p_path));
    });
}
torchfea_status torchfea_result_displacement(const torchfea_result *p_result, double *p_out, size_t p_count)
{
    return guarded([&] {
        require(p_result && p_out && p_count == 3 * p_result->m_result.m_displacement.size());
        std::memcpy(p_out, p_result->m_result.m_displacement.data(), p_count * sizeof(double));
    });
}

torchfea_status torchfea_model_from_snapshot(int64_t p_id, const torchfea_model *p_settings,
                                                  torchfea_model **p_out)
{
    return guarded([&] {
        require(p_out);
        *p_out = nullptr;
        auto result = std::make_unique<torchfea_model>();
        result->m_model.m_assembly = get_tensor_assembly(p_id)->analysis_copy();
        if (p_settings)
        {
            std::shared_lock lock(p_settings->m_mutex);
            result->m_model.m_solver = p_settings->m_model.m_solver->clone();
            result->m_model.m_assembly.m_device = p_settings->m_model.m_assembly.m_device;
        }
        *p_out = result.release();
    });
}
torchfea_status torchfea_assembly_share_snapshot(const torchfea_model *p_model, int64_t *p_id)
{
    return guarded([&] {
        require(p_model && p_id);
        std::shared_lock lock(p_model->m_mutex);
        *p_id = share_tensor_assembly(p_model->m_model.m_assembly.analysis_copy());
    });
}
void torchfea_assembly_release_snapshot(int64_t p_id)
{
    release_tensor_assembly(p_id);
}

torchfea_status torchfea_model_clone(const torchfea_model *p_model, torchfea_model **p_out)
{
    return guarded([&] {
        require(p_out);
        *p_out = nullptr;
        require(p_model);
        std::shared_lock lock(p_model->m_mutex);
        auto model = p_model->m_model;
        *p_out = new torchfea_model{std::move(model), p_model->m_original_input};
    });
}
torchfea_status torchfea_assembly_item_count(const torchfea_model *p_model, torchfea_item_kind p_kind, size_t *p_out)
{
    return guarded([&] {
        require(p_model && p_out);
        std::shared_lock lock(p_model->m_mutex);
        const auto &assembly = p_model->m_model.m_assembly;
        switch (p_kind)
        {
        case TORCHFEA_PRESSURE:
            *p_out = assembly.m_placed_loads.size();
            break;
        case TORCHFEA_BOUNDARY:
            *p_out = assembly.m_boundaries.size();
            break;
        case TORCHFEA_REFERENCE_POINT:
            *p_out = assembly.m_placed_reference_points.size();
            break;
        case TORCHFEA_COUPLE:
            *p_out = assembly.m_placed_constraints.size();
            break;
        default:
            throw std::invalid_argument("Unknown assembly item kind");
        }
    });
}
torchfea_status torchfea_assembly_get_item_info(const torchfea_model *p_model, torchfea_item_kind p_kind,
                                       size_t p_index, torchfea_item_info *p_out)
{
    return guarded([&] {
        require(p_model && p_out);
        std::shared_lock lock(p_model->m_mutex);
        const auto &assembly = p_model->m_model.m_assembly;
        thread_local std::array<std::string, 3> names;
        *p_out = {};
        switch (p_kind)
        {
        case TORCHFEA_PRESSURE: {
            const auto &[name, registered] = assembly.m_placed_loads.at(p_index);
            const auto &load = *registered;
            const auto fields = load._serialize();
            const auto values = load.values();
            names = {name, "", ""};
            p_out->m_value = values[0];
            if (load.kind() == LoadKind::pressure)
            {
                names[1] = std::get<std::string>(fields.at("instance_name"));
                names[2] = std::get<std::string>(fields.at("surface_set"));
            }
            else if (load.kind() == LoadKind::body_force)
            {
                names[1] = std::get<std::string>(fields.at("_instance_name"));
                names[2] = std::get<std::string>(fields.at("_element_name"));
            }
            else if (load.kind() == LoadKind::penalty_dof)
            {
                names[1] = std::get<std::string>(fields.at("obj_name"));
                p_out->m_value = static_cast<double>(std::get<int64_t>(fields.at("s")));
            }
            else if (load.kind() == LoadKind::contact || load.kind() == LoadKind::contact_self)
            {
                names[1] = std::get<std::string>(fields.at("instance_name1"));
                nlohmann::json target{{"instance_name2", std::get<std::string>(fields.at("instance_name2"))},
                                     {"surface_name1", std::get<std::string>(fields.at("surface_name1"))},
                                     {"surface_name2", std::get<std::string>(fields.at("surface_name2"))},
                                     {"mesh_size", std::get<double>(fields.at("mesh_size"))},
                                     {"pair_batch_size", std::get<int64_t>(fields.at("pair_batch_size"))}};
                if (load.kind() == LoadKind::contact_self)
                {
                    target["ignore_min_normal"] = std::get<double>(fields.at("_ignore_min_normal"));
                    target["ignore_max_normal"] = std::get<double>(fields.at("_ignore_max_normal"));
                    target["initial_detact_ratio"] = std::get<double>(fields.at("_initial_detact_ratio"));
                }
                names[2] = target.dump();
            }
            else if (fields.contains("second_reference_index"))
                p_out->m_value = std::get<int64_t>(fields.at("second_reference_index"));
            p_out->m_reference = fields.contains("reference_index") ? std::get<int64_t>(fields.at("reference_index")) : -1;
            std::copy_n(values.begin(), std::min(values.size(), std::size(p_out->m_location)), p_out->m_location);
            break;
        }
        case TORCHFEA_BOUNDARY: {
            const auto &[name, boundary] = assembly.m_boundaries.at(p_index);
            const auto fields = boundary->_serialize();
            names = {name, "", ""};
            p_out->m_reference = -1;
            if (fields.contains("instance_name"))
            {
                names[1] = std::get<std::string>(fields.at("instance_name"));
                names[2] = std::get<std::string>(fields.at("set_nodes_name"));
            }
            else if (fields.contains("reference_index"))
                p_out->m_reference = std::get<int64_t>(fields.at("reference_index"));
            else
            {
                const auto &references = assembly.m_placed_reference_points;
                const auto point = std::ranges::find(references, std::get<std::string>(fields.at("rp_name")),
                                                     &ReferencePoint::m_name);
                require(point != references.end());
                p_out->m_reference = static_cast<int32_t>(point - references.begin());
            }
            int axes = 0;
            for (const auto axis : std::get<std::vector<int64_t>>(fields.at("indexDoF")))
                axes |= 1 << axis;
            p_out->m_value = axes;
            break;
        }
        case TORCHFEA_REFERENCE_POINT: {
            const auto &rp = assembly.m_placed_reference_points.at(p_index);
            names = {rp.m_name, "", ""};
            std::copy_n(rp.m_node.const_data_ptr<double>(), 3, p_out->m_location);
            break;
        }
        case TORCHFEA_COUPLE: {
            const auto &couple = assembly.m_placed_constraints.at(p_index);
            names = {couple.m_name, couple.m_instance_name, couple.m_set_nodes_name};
            p_out->m_reference = couple.m_reference_point;
            break;
        }
        default:
            throw std::invalid_argument("Unknown assembly item kind");
        }
        p_out->m_name = names[0].c_str();
        p_out->m_instance = names[1].c_str();
        p_out->m_set_name = names[2].c_str();
    });
}
torchfea_status torchfea_assembly_add_vector_load(torchfea_model *p_model, int32_t p_kind, const char *p_instance,
                                         const char *p_set, int32_t p_reference, const double *p_values,
                                         const char *p_name)
{
    return guarded([&] {
        require(p_model && p_name && p_values && p_kind >= 1 && p_kind <= 3);
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        const auto parameters = at::tensor(at::ArrayRef<double>(p_values, 3), at::kDouble);
        const auto kind = static_cast<LoadKind>(p_kind);
        if (kind == LoadKind::body_force)
            assembly.add_load(p_name, std::make_shared<BodyForce>(p_instance ? p_instance : "", p_set ? p_set : "", parameters));
        else if (kind == LoadKind::concentrated_force)
            assembly.add_load(p_name, std::make_shared<Concentrate_Force>(p_reference, parameters));
        else
            assembly.add_load(p_name, std::make_shared<Moment>(p_reference, parameters));
    });
}
torchfea_status torchfea_assembly_load_kind(const torchfea_model *p_model, size_t p_index, int32_t *p_kind)
{
    return guarded([&] {
        require(p_model && p_kind);
        std::shared_lock lock(p_model->m_mutex);
        *p_kind = static_cast<int>(p_model->m_model.m_assembly.m_placed_loads.at(p_index).second->kind());
    });
}
torchfea_status torchfea_assembly_set_node_set(torchfea_model *p_model, const char *p_name, const int32_t *p_nodes,
                                      size_t p_count, int32_t p_delete)
{
    return guarded([&] {
        require(p_model && p_name && *p_name && (!p_count || p_nodes));
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        if (p_delete)
        {
            require(assembly.node_set(p_name).has_value());
            assembly.m_node_set_changes[p_name] = std::nullopt;
        }
        else
        {
            std::vector<int> nodes;
            for (size_t i = 0; i < p_count; ++i)
            {
                require(p_nodes[i] >= 0 && static_cast<size_t>(p_nodes[i]) < assembly.m_placed_mesh->m_nodes.size());
                nodes.push_back(p_nodes[i]);
            }
            assembly.m_node_set_changes[p_name] = std::move(nodes);
        }
    });
}
torchfea_status torchfea_assembly_get_load_tensor(const torchfea_model *p_model, size_t p_index, void **p_tensor)
{
    return guarded([&] {
        require(p_tensor);
        *p_tensor = nullptr;
        require(p_model);
        std::shared_lock lock(p_model->m_mutex);
        *p_tensor = new Tensor(p_model->m_model.m_assembly.m_placed_loads.at(p_index).second->parameters());
    });
}
torchfea_status torchfea_assembly_set_load_tensor(torchfea_model *p_model, size_t p_index, const void *p_tensor)
{
    return guarded([&] {
        require(p_tensor);
        auto tensor = *static_cast<const Tensor *>(p_tensor);
        require(p_model && tensor.device().is_cpu() && tensor.scalar_type() == at::kDouble &&
                tensor.dim() == 1 && tensor.is_contiguous() && at::isfinite(tensor).all().item<bool>());
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_assembly.set_load_parameters(p_index, std::move(tensor));
    });
}
torchfea_status torchfea_assembly_set_all_load_parameters(torchfea_model *p_model, torchfea_array p_values)
{
    return guarded([&] {
        require(p_model && (p_values.m_data || !p_values.m_count));
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        require(p_values.m_count == assembly.load_parameter_count());
        if (!p_values.m_count)
            return;
        assembly.set_load_parameters(at::tensor(at::ArrayRef<double>(p_values.m_data, p_values.m_count), at::kDouble));
    });
}
torchfea_status torchfea_assembly_set_load_parameters(torchfea_model *p_model, size_t p_index, torchfea_array p_values)
{
    return guarded([&] {
        require(p_model && p_values.m_data);
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        require(static_cast<size_t>(assembly.m_placed_loads.at(p_index).second->parameters().numel()) == p_values.m_count &&
                std::all_of(p_values.m_data, p_values.m_data + p_values.m_count,
                            [](double p_value) { return std::isfinite(p_value); }));
        assembly.set_load_parameters(p_index, at::tensor(at::ArrayRef<double>(p_values.m_data, p_values.m_count),
                                                        at::kDouble));
    });
}
torchfea_status torchfea_assembly_set_pressure(torchfea_model *p_model, size_t p_index, double p_value)
{
    return guarded([&] {
        require(p_model && std::isfinite(p_value));
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        require(assembly.m_placed_loads.at(p_index).second->kind() == LoadKind::pressure);
        assembly.set_load_parameters(p_index, at::tensor({p_value}, at::kDouble));
    });
}
torchfea_status torchfea_static_solver_get_options(const torchfea_model *p_model, double *p_tolerance,
                                            int32_t *p_iterations)
{
    return guarded([&] {
        require(p_model && p_tolerance && p_iterations);
        std::shared_lock lock(p_model->m_mutex);
        *p_tolerance = p_model->m_model.static_solver().m_tol_error;
        *p_iterations = p_model->m_model.static_solver().m_maximum_iteration;
    });
}
torchfea_status torchfea_static_solver_set_options(torchfea_model *p_model, double p_tolerance, int32_t p_iterations)
{
    return guarded([&] {
        require(p_model && p_tolerance > 0 && std::isfinite(p_tolerance) && p_iterations > 0);
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.static_solver().m_tol_error = p_tolerance;
        p_model->m_model.static_solver().m_maximum_iteration = p_iterations;
    });
}
torchfea_status torchfea_static_solver_set_device(torchfea_model *p_model, const char *p_device)
{
    return guarded([&] {
        require(p_model && p_device);
        at::Device device(p_device);
        require(device.is_cuda() || device == at::Device(at::kCPU));
        if (device.is_cuda())
        {
            // Register LibTorch's CUDA dispatch kernels for standalone callers too.
#ifdef _WIN32
            static const at::DynamicLibrary cuda_backend("torch_cuda.dll");
#else
            static const at::DynamicLibrary cuda_backend("libtorch_cuda.so");
#endif
            device = at::empty({0}, at::TensorOptions().device(device)).device();
        }
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_assembly.m_device = device;
    });
}
torchfea_status torchfea_result_coordinates(const torchfea_result *p_result, double *p_out, size_t p_count,
                                     size_t *p_out_count)
{
    return guarded([&] {
        require(p_result && p_out_count);
        const auto coordinates = p_result->m_result.m_GC.to(at::kCPU).contiguous();
        require(p_out ? p_count == coordinates.numel() : p_count == 0);
        *p_out_count = coordinates.numel();
        if (p_out)
        {
            std::copy_n(coordinates.const_data_ptr<double>(), coordinates.numel(), p_out);
        }
    });
}

torchfea_status torchfea_assembly_instance_name(const torchfea_model *p_model, const char **p_out)
{
    return guarded([&] {
        require(p_model && p_out);
        std::shared_lock lock(p_model->m_mutex);
        const auto &part = p_model->m_model.m_assembly.m_placed_mesh;
        *p_out = part ? part->m_name.c_str() : "";
    });
}
torchfea_status torchfea_assembly_positions(const torchfea_model *p_model, const double *p_gc, size_t p_count,
                                   double *p_out, size_t p_out_count)
{
    return guarded([&] {
        require(p_model && p_gc && p_out);
        std::shared_lock lock(p_model->m_mutex);
        auto assembly = p_model->m_model.m_assembly.analysis_copy();
        assembly.define_required_DoFs();
        require(p_count == static_cast<size_t>(assembly.size()) &&
                p_out_count == 3 * assembly.m_placed_mesh->m_nodes.size());
        const auto gc = at::tensor(at::ArrayRef<double>(p_gc, p_count), at::kDouble);
        const auto positions = (assembly.placed_nodes() + assembly.displacement(gc)).contiguous();
        std::memcpy(p_out, positions.data_ptr<double>(), sizeof(double) * p_out_count);
    });
}

torchfea_status torchfea_result_load(const char *p_path, torchfea_result **p_out)
{
    return guarded([&] {
        require(p_out);
        *p_out = nullptr;
        require(p_path);
        auto result = StaticResult::load(native_path(p_path));
        *p_out = new torchfea_result{std::move(result)};
    });
}
torchfea_status torchfea_result_time(const torchfea_result *p_result, double *p_out)
{
    return guarded([&] {
        require(p_result && p_out);
        *p_out = p_result->m_result.m_total_time;
    });
}

torchfea_status torchfea_assembly_with_nodes(const torchfea_model *p_model, torchfea_array p_nodes,
                                    torchfea_model **p_out)
{
    return guarded([&] {
        require(p_out);
        *p_out = nullptr;
        require(p_model && (p_nodes.m_data || !p_nodes.m_count));
        std::shared_lock lock(p_model->m_mutex);
        auto model = p_model->m_model;
        auto &assembly = model.m_assembly;
        require(p_nodes.m_count == 3 * assembly.m_placed_mesh->m_nodes.size());
        assembly.set_placed_nodes(at::tensor(at::ArrayRef<double>(p_nodes.m_data, p_nodes.m_count), at::kDouble)
                                      .reshape({-1, 3}));
        *p_out = new torchfea_model{std::move(model), p_model->m_original_input};
    });
}
torchfea_status torchfea_result_loads(const torchfea_result *p_result, double *p_out, size_t p_count,
                                      size_t *p_size)
{
    return guarded([&] {
        require(p_result && p_size);
        const auto &conditions = p_result->m_result.m_work_conditions;
        size_t count = 0;
        for (const auto &[name, value] : conditions.m_load_info)
            if (conditions.is_load_enabled(name))
                count += value.numel();
        require(p_out ? p_count == count : !p_count);
        *p_size = count;
        if (p_out)
            for (const auto &[name, value] : conditions.m_load_info)
                if (conditions.is_load_enabled(name))
                {
                    const auto values = value.contiguous();
                    const std::span components(values.const_data_ptr<double>(), values.numel());
                    p_out = std::ranges::copy(components, p_out).out;
                }
    });
}
torchfea_status torchfea_result_load_name(const torchfea_result *p_result, size_t p_index, const char **p_out)
{
    return guarded([&] {
        require(p_result && p_out);
        const auto &conditions = p_result->m_result.m_work_conditions;
        for (const auto &[name, value] : conditions.m_load_info)
            if (conditions.is_load_enabled(name))
            {
                const auto count = static_cast<size_t>(value.numel());
                if (p_index < count)
                {
                    *p_out = name.c_str();
                    return;
                }
                p_index -= count;
            }
        throw std::out_of_range("Load component index out of range");
    });
}
torchfea_status torchfea_static_solver_get_sensitivity(const torchfea_model *p_model, torchfea_array p_gc,
                                         torchfea_objective_derivatives p_objective,
                                         torchfea_work_derivative p_work, void *p_context, double *p_out,
                                         size_t p_design_count)
{
    return guarded([&] {
        require(p_model && p_gc.m_data && p_objective && p_work && (p_out || !p_design_count));
        Assembly assembly;
        StaticImplicitSolver solver;
        {
            std::shared_lock lock(p_model->m_mutex);
            assembly = p_model->m_model.m_assembly;
            solver = p_model->m_model.static_solver();
        }
        const auto gc = at::tensor(at::ArrayRef<double>(p_gc.m_data, p_gc.m_count), at::kDouble);
        const auto objective_gc = at::empty_like(gc);
        const auto objective_design = at::empty({static_cast<int64_t>(p_design_count)}, at::kDouble);
        if (!p_objective(p_context, objective_gc.data_ptr<double>(), p_gc.m_count,
                         objective_design.data_ptr<double>(), p_design_count))
            throw std::runtime_error("Objective differentiation failed");

        const auto work_derivative = [&](const Tensor &p_adjoint) {
            auto design = at::empty_like(objective_design);
            if (!p_work(p_context, p_adjoint.const_data_ptr<double>(), p_gc.m_count,
                        design.data_ptr<double>(), p_design_count))
                throw std::runtime_error("Residual work differentiation failed");
            return design;
        };
        const auto gradient = solver.get_sensitivity(assembly, gc, objective_gc, objective_design, work_derivative);
        if (p_design_count)
            std::copy_n(gradient.const_data_ptr<double>(), p_design_count, p_out);
    });
}

torchfea_status torchfea_assembly_field(const torchfea_model *p_model, torchfea_field p_field,
                                        torchfea_array p_gc, torchfea_array p_nodes, torchfea_array p_loads,
                                        double *p_out, size_t p_count, torchfea_graph **p_graph)
{
    return guarded([&] {
        if (p_graph)
            *p_graph = nullptr;
        require(p_model && p_gc.m_data && p_nodes.m_data && (p_loads.m_data || !p_loads.m_count) && p_out);
        std::shared_lock lock(p_model->m_mutex);
        auto assembly = p_model->m_model.m_assembly.analysis_copy();
        require(p_nodes.m_count == 3 * assembly.m_placed_mesh->m_nodes.size() &&
                p_loads.m_count == assembly.load_parameter_count());
        require((p_field == TORCHFEA_FORCE && p_count == p_gc.m_count) ||
                (p_field == TORCHFEA_DISPLACEMENT && p_count == p_nodes.m_count));
        at::AutoGradMode grad(p_graph || p_field == TORCHFEA_FORCE);
        auto graph = std::make_unique<torchfea_graph>();
        for (const auto array : {p_gc, p_nodes, p_loads})
        {
            auto tensor = at::empty({static_cast<int64_t>(array.m_count)}, at::kDouble);
            if (array.m_count)
                std::memcpy(tensor.data_ptr<double>(), array.m_data, array.m_count * sizeof(double));
            graph->m_inputs.push_back(tensor.set_requires_grad(p_graph || graph->m_inputs.empty()));
        }
        const auto &gc = graph->m_inputs[0];
        assembly.set_placed_nodes(graph->m_inputs[1].view({-1, 3}));
        if (p_field == TORCHFEA_FORCE)
        {
            assembly.set_load_parameters(graph->m_inputs[2]);
            assembly.initialize_placed_mesh(false);
            graph->m_output = assembly.assemble_force(gc);
        }
        else
            graph->m_output = assembly.displacement(gc);
        const auto values = graph->m_output.contiguous();
        std::memcpy(p_out, values.data_ptr<double>(), p_count * sizeof(double));
        if (p_graph)
            *p_graph = graph.release();
    });
}
torchfea_status torchfea_graph_backward(const torchfea_graph *p_graph, torchfea_array p_seed, double *p_gc,
                                  double *p_nodes, double *p_loads)
{
    return guarded([&] {
        require(p_graph && p_seed.m_data && p_seed.m_count == static_cast<size_t>(p_graph->m_output.numel()));
        const auto seed = at::empty_like(p_graph->m_output).contiguous();
        std::memcpy(seed.data_ptr<double>(), p_seed.m_data, p_seed.m_count * sizeof(double));
        std::vector<Tensor> inputs;
        std::vector<double *> outputs;
        const std::array buffers{p_gc, p_nodes, p_loads};
        for (size_t i = 0; i < buffers.size(); ++i)
        {
            if (buffers[i])
            {
                inputs.push_back(p_graph->m_inputs[i]);
                outputs.push_back(buffers[i]);
            }
        }
        if (inputs.empty())
            return;
        const auto derivatives =
            torch::autograd::grad({p_graph->m_output}, inputs, {seed}, true, false, true);
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            if (derivatives[i].defined())
                std::memcpy(outputs[i], derivatives[i].contiguous().data_ptr<double>(),
                            inputs[i].numel() * sizeof(double));
            else
                std::fill_n(outputs[i], inputs[i].numel(), 0.);
        }
    });
}
void torchfea_graph_free(torchfea_graph *p_graph)
{
    delete p_graph;
}
