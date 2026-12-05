#include "torchfea.h"
#include "bindings/tensor_assembly.h"
#include "controller.h"
#include "model/assembly/mesh_builder.h"
#include "model/elements/reference_cell.h"
#include "utils/logger.h"
#include "io/archive.h"
#include "io/inp_records.h"
#include "model/assembly/potential.h"
#include <torch/csrc/autograd/autograd.h>
#include <ATen/DynamicLibrary.h>
#include "model/assembly/reduced_coordinates.h"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <shared_mutex>
using namespace torchfea;
struct torchfea_model
{
    FEAController m_model;
    mutable std::shared_mutex m_mutex;
};
struct torchfea_result
{
    StaticResult m_result;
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
} // namespace
torchfea_status torchfea_create_assembly(const torchfea_instance_mesh *p_instances, size_t p_count,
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
            require(instance.m_name && (nodes.data || !nodes.count));
            builder.add_instance(instance.m_name, {nodes.data, nodes.count});
        }
        for (const auto &table : std::span(p_tables, p_table_count))
        {
            require(table.m_name && (table.m_indices || !table.m_count));
            builder.add_table(table.m_instance, table.m_name, table.m_type ? table.m_type : "",
                              {table.m_indices, table.m_count});
        }
        auto model = std::make_unique<torchfea_model>();
        model->m_model.m_assembly.m_instance.m_part = std::make_shared<Part>(std::move(builder).finish());
        *p_out_model = model.release();
    });
}
torchfea_status torchfea_set_instance_enabled(torchfea_model *p_model, const char *p_name, bool p_enabled)
{
    return guarded([&] {
        require(p_model && p_name);
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        const auto &part = *assembly.m_instance.m_part;
        require(part.m_instance_sizes.contains(p_name) || (part.m_instance_sizes.empty() && part.m_name == p_name));
        if (p_enabled)
            assembly.m_disabled_instances.erase(p_name);
        else
            assembly.m_disabled_instances.emplace(p_name);
    });
}
torchfea_status torchfea_input_text(const torchfea_model *p_model, const char **p_text, size_t *p_size)
{
    return guarded([&] {
        require(p_model && p_text && p_size);
        std::shared_lock lock(p_model->m_mutex);
        const auto &input = p_model->m_model.m_input.m_text;
        *p_text = input.data();
        *p_size = input.size();
    });
}
torchfea_status torchfea_set_block_material(torchfea_model *p_model, const char *p_instance,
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
        const auto &part = *assembly.m_instance.m_part;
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
            require(parameter.m_rank <= 2 && parameter.m_values.data);
            std::vector<int64_t> shape;
            size_t count = 1;
            for (size_t axis = 0; axis < parameter.m_rank; ++axis)
            {
                const size_t extent = parameter.m_shape[axis];
                require(extent && extent <= INT_MAX / count);
                shape.push_back(extent);
                count *= extent;
            }
            require(count == parameter.m_values.count);
            region.m_parameters.push_back(
                at::tensor(at::ArrayRef<double>(parameter.m_values.data, count), at::kDouble)
                    .reshape(shape));
        }
        auto &regions = assembly.m_material_overrides[key];
        const auto found = std::find_if(regions.begin(), regions.end(),
                                        [&](const auto &p_other) { return p_other.m_name == p_region; });
        if (found == regions.end())
            regions.push_back(std::move(region));
        else
            *found = std::move(region);
    });
}
uint32_t torchfea_abi_version(void)
{
    return TORCHFEA_ABI_VERSION;
}
const char *torchfea_error(void)
{
    return last_error.data();
}
torchfea_status torchfea_enable_logging(int32_t p_level, const char *p_log_path, int32_t p_file_level)
{
    return guarded([&] {
        Logger::instance().configure(p_level, p_log_path ? native_path(p_log_path) : std::filesystem::path{},
                                     p_file_level);
    });
}
void torchfea_disable_logging(void)
{
    Logger::instance().disable();
}
torchfea_status torchfea_log_message(int32_t p_level, const char *p_name, const char *p_message)
{
    return guarded([&] {
        require(p_name && p_message);
        Logger::instance().write(p_level, p_name, p_message);
    });
}
void torchfea_free_model(torchfea_model *p_model)
{
    delete p_model;
}
void torchfea_free_result(torchfea_result *p_result)
{
    delete p_result;
}
torchfea_status torchfea_read_inp(const char *p_path, torchfea_model **p_out_model)
{
    return guarded([&] {
        require(p_out_model);
        *p_out_model = nullptr;
        require(p_path);
        *p_out_model = new torchfea_model{FEAController::from_inp(FeaInp::read(native_path(p_path)))};
    });
}
torchfea_status torchfea_read_inp_text(const char *p_text, size_t p_length, torchfea_model **p_out_model)
{
    return guarded([&] {
        require(p_out_model);
        *p_out_model = nullptr;
        require(p_text);
        *p_out_model = new torchfea_model{FEAController::from_inp(FeaInp{std::string(p_text, p_length)})};
    });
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
torchfea_status torchfea_load_model(const char *p_path, torchfea_model **p_out_model)
{
    return guarded([&] {
        require(p_out_model);
        *p_out_model = nullptr;
        require(p_path);
        *p_out_model = new torchfea_model{FEAController::load_model(native_path(p_path))};
    });
}
torchfea_status torchfea_add_pressure(torchfea_model *p_model, const char *p_instance, const char *p_surface,
                                      double p_pressure, const char *p_name)
{
    return guarded([&] {
        require(p_model && p_instance && p_surface);
        std::unique_lock lock(p_model->m_mutex);
        auto &assembly = p_model->m_model.m_assembly;
        const std::string name = p_name ? p_name : "pressure-" + std::to_string(assembly.m_loads.size() + 1);
        assembly.add_load({LoadKind::pressure, p_instance, p_surface, name, {p_pressure}});
    });
}
torchfea_status torchfea_fix_nodes(torchfea_model *p_model, const char *p_instance, const char *p_node_set)
{
    return torchfea_add_named_boundary(p_model, p_instance, p_node_set, nullptr);
}
torchfea_status torchfea_add_named_boundary(torchfea_model *p_model, const char *p_instance,
                                            const char *p_node_set, const char *p_name)
{
    return guarded([&] {
        require(p_model && p_instance && p_node_set);
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_assembly.add_boundary({p_instance, p_node_set, p_name ? p_name : ""});
    });
}
torchfea_status torchfea_add_boundary_components(torchfea_model *p_model, const char *p_instance,
                                                 const char *p_node_set, int32_t p_reference, int32_t p_axes,
                                                 const char *p_name)
{
    return guarded([&] {
        require(p_model && p_name && (p_reference >= 0 || (p_instance && p_node_set)));
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_assembly.add_boundary(
            {p_instance ? p_instance : "", p_node_set ? p_node_set : "", p_name, p_axes, p_reference});
    });
}
torchfea_status torchfea_add_reference_point(torchfea_model *p_model, double p_x, double p_y, double p_z,
                                             int32_t *p_out_index)
{
    return torchfea_add_named_reference(p_model, p_x, p_y, p_z, nullptr, p_out_index);
}
torchfea_status torchfea_add_named_reference(torchfea_model *p_model, double p_x, double p_y, double p_z,
                                             const char *p_name, int32_t *p_out_index)
{
    return guarded([&] {
        require(p_model && p_out_index);
        std::unique_lock lock(p_model->m_mutex);
        *p_out_index =
            p_model->m_model.m_assembly.add_reference_point({{p_x, p_y, p_z}, p_name ? p_name : ""});
    });
}
torchfea_status torchfea_couple(torchfea_model *p_model, const char *p_instance, const char *p_node_set,
                                int32_t p_reference)
{
    return torchfea_add_named_couple(p_model, p_instance, p_node_set, p_reference, nullptr);
}
torchfea_status torchfea_add_named_couple(torchfea_model *p_model, const char *p_instance,
                                          const char *p_node_set, int32_t p_reference, const char *p_name)
{
    return guarded([&] {
        require(p_model && p_instance && p_node_set);
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_assembly.add_constraint(
            {p_instance, p_node_set, p_reference, p_name ? p_name : ""});
    });
}
torchfea_status torchfea_save_model(const torchfea_model *p_model, const char *p_path)
{
    return torchfea_save_model_options(p_model, p_path, true);
}
torchfea_status torchfea_save_model_options(const torchfea_model *p_model, const char *p_path,
                                            bool p_include_source)
{
    return guarded([&] {
        require(p_model && p_path);
        std::shared_lock lock(p_model->m_mutex);
        p_model->m_model.save_model(native_path(p_path), p_include_source);
    });
}
torchfea_status torchfea_mesh_cells(const torchfea_model *p_model, const char *p_type,
                                    const int32_t **p_indices, size_t *p_count, size_t *p_width)
{
    return guarded([&] {
        require(p_model && p_type && p_indices && p_count && p_width);
        std::shared_lock lock(p_model->m_mutex);
        const auto &cells = p_model->m_model.m_assembly.m_instance.m_part->m_cells;
        *p_width = reference_cell(p_type).m_coefficients.size();
        const auto found = cells.find(p_type);
        *p_count = found == cells.end() ? 0 : found->second.size() / *p_width;
        *p_indices = found == cells.end() ? nullptr : found->second.data();
    });
}
torchfea_status torchfea_mesh(const torchfea_model *p_model, const char *p_surface,
                              torchfea_mesh_view *p_out_view)
{
    return guarded([&] {
        require(p_model && p_out_view);
        std::shared_lock lock(p_model->m_mutex);
        auto &part = *p_model->m_model.m_assembly.m_instance.m_part;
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
torchfea_status torchfea_solve(const torchfea_model *p_model, const double *p_load_parameters, size_t p_count,
                               double p_tolerance, const char *p_log_path, torchfea_result **p_out_result)
{
    return guarded([&] {
        require(p_out_result);
        *p_out_result = nullptr;
        require(p_model);
        Assembly assembly;
        StaticImplicitSolver solver;
        {
            std::shared_lock lock(p_model->m_mutex);
            assembly = p_model->m_model.m_assembly;
            solver = p_model->m_model.m_solver;
        }
        require(p_load_parameters ? p_count == assembly.load_parameter_count() : p_count == 0);
        if (p_load_parameters)
        {
            size_t index = 0;
            for (auto &load : assembly.m_loads)
                for (auto &value : load.m_parameters)
                    value = p_load_parameters[index++];
        }
        solver.m_tolerance = p_tolerance;
        solver.m_strict_tolerance = true;
        std::ofstream log;
        if (p_log_path)
        {
            log = Logger::instance().open_iteration_trace(native_path(p_log_path));
        }
        auto result = solver.solve(
            assembly, p_log_path ? std::optional<std::reference_wrapper<std::ostream>>(log) : std::nullopt);
        if (!result.m_converged)
            throw std::runtime_error("Static equilibrium did not converge");
        *p_out_result = new torchfea_result{std::move(result)};
    });
}
torchfea_status torchfea_solve_from(const torchfea_model *p_model, const double *p_initial, size_t p_count,
                                    double p_tolerance, torchfea_result **p_out_result)
{
    return torchfea_solve_equilibrium(p_model, p_initial, p_count, &p_tolerance, p_out_result);
}
torchfea_status torchfea_solve_equilibrium(const torchfea_model *p_model, const double *p_initial,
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
            model.m_assembly = p_model->m_model.m_assembly;
            model.m_solver = p_model->m_model.m_solver;
        }
        if (p_tolerance)
        {
            model.m_solver.m_tolerance = *p_tolerance;
            model.m_solver.m_strict_tolerance = true;
        }
        *p_out_result = new torchfea_result{model.m_solver.solve(
            model.m_assembly, std::nullopt, Eigen::Map<const Vector>(p_initial, p_count))};
    });
}
torchfea_status torchfea_set_continuation(torchfea_model *p_model, const torchfea_continuation *p_options)
{
    return guarded([&] {
        require(p_model && p_options);
        Continuation controls{p_options->initial_increment, p_options->maximum_increment,
                              p_options->minimum_increment, p_options->cutback_factor,
                              p_options->growth_factor,     p_options->maximum_cutbacks};
        controls.validate();
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_solver.m_continuation = controls;
    });
}
torchfea_status torchfea_get_continuation(const torchfea_model *p_model, torchfea_continuation *p_options)
{
    return guarded([&] {
        require(p_model && p_options);
        std::shared_lock lock(p_model->m_mutex);
        const auto &controls = p_model->m_model.m_solver.m_continuation;
        *p_options = {controls.m_initial, controls.m_maximum, controls.m_minimum,
                      controls.m_cutback, controls.m_growth,  controls.m_max_cutbacks};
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
        const auto &times = p_result->m_result.m_time_items[p_stage];
        *p_size = times.size();
        require(p_out ? p_count == times.size() : p_count == 0);
        if (p_out)
            std::copy(times.begin(), times.end(), p_out);
    });
}
torchfea_status torchfea_get_result_info(const torchfea_result *p_result, torchfea_result_info *p_out_info)
{
    return guarded([&] {
        require(p_result && p_out_info);
        auto &result = p_result->m_result;
        *p_out_info = {result.m_displacement.size(), result.m_iterations, result.m_energy, result.m_residual};
    });
}
torchfea_status torchfea_save_result(const torchfea_result *p_result, const char *p_path)
{
    return guarded([&] {
        require(p_result && p_path);
        p_result->m_result.save(native_path(p_path));
    });
}
torchfea_status torchfea_displacement(const torchfea_result *p_result, double *p_out, size_t p_count)
{
    return guarded([&] {
        require(p_result && p_out && p_count == 3 * p_result->m_result.m_displacement.size());
        std::memcpy(p_out, p_result->m_result.m_displacement.data(), p_count * sizeof(double));
    });
}

torchfea_status torchfea_apply_material_snapshot(torchfea_model *p_model, int64_t p_id)
{
    return guarded([&] {
        require(p_model);
        std::unique_lock lock(p_model->m_mutex);
        apply_material_snapshot(p_model->m_model.m_assembly, p_id);
    });
}
torchfea_status torchfea_share_tensor_assembly(const torchfea_model *p_model, int64_t *p_id)
{
    return guarded([&] {
        require(p_model && p_id);
        std::shared_lock lock(p_model->m_mutex);
        *p_id = share_tensor_assembly(p_model->m_model.m_assembly);
    });
}
void torchfea_release_tensor_assembly(int64_t p_id)
{
    release_tensor_assembly(p_id);
}

torchfea_status torchfea_clone_model(const torchfea_model *p_model, torchfea_model **p_out)
{
    return guarded([&] {
        require(p_out);
        *p_out = nullptr;
        require(p_model);
        std::shared_lock lock(p_model->m_mutex);
        *p_out = new torchfea_model{p_model->m_model};
    });
}
torchfea_status torchfea_item_count(const torchfea_model *p_model, torchfea_item_kind p_kind, size_t *p_out)
{
    return guarded([&] {
        require(p_model && p_out);
        std::shared_lock lock(p_model->m_mutex);
        const auto &assembly = p_model->m_model.m_assembly;
        switch (p_kind)
        {
        case TORCHFEA_PRESSURE:
            *p_out = assembly.m_loads.size();
            break;
        case TORCHFEA_BOUNDARY:
            *p_out = assembly.m_boundaries.size();
            break;
        case TORCHFEA_REFERENCE_POINT:
            *p_out = assembly.m_reference_points.size();
            break;
        case TORCHFEA_COUPLE:
            *p_out = assembly.m_constraints.size();
            break;
        default:
            throw std::invalid_argument("Unknown assembly item kind");
        }
    });
}
torchfea_status torchfea_get_item_info(const torchfea_model *p_model, torchfea_item_kind p_kind,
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
            const auto &load = assembly.m_loads.at(p_index);
            names = {load.m_name, load.m_instance, load.m_set};
            p_out->value = load.m_parameters[0];
            p_out->reference = load.m_reference;
            std::copy(load.m_parameters.begin(), load.m_parameters.end(), p_out->location);
            break;
        }
        case TORCHFEA_BOUNDARY: {
            const auto &bc = assembly.m_boundaries.at(p_index);
            names = {bc.m_name, bc.m_instance, bc.m_node_set};
            p_out->reference = bc.m_reference;
            p_out->value = bc.m_axes;
            break;
        }
        case TORCHFEA_REFERENCE_POINT: {
            const auto &rp = assembly.m_reference_points.at(p_index);
            names = {rp.m_name, "", ""};
            std::copy(rp.m_location.begin(), rp.m_location.end(), p_out->location);
            break;
        }
        case TORCHFEA_COUPLE: {
            const auto &couple = assembly.m_constraints.at(p_index);
            names = {couple.m_name, couple.m_instance, couple.m_node_set};
            p_out->reference = couple.m_reference_point;
            break;
        }
        default:
            throw std::invalid_argument("Unknown assembly item kind");
        }
        p_out->name = names[0].c_str();
        p_out->instance = names[1].c_str();
        p_out->set_name = names[2].c_str();
    });
}
torchfea_status torchfea_add_vector_load(torchfea_model *p_model, int32_t p_kind, const char *p_instance,
                                         const char *p_set, int32_t p_reference, const double *p_values,
                                         const char *p_name)
{
    return guarded([&] {
        require(p_model && p_name && p_values && p_kind >= 1 && p_kind <= 3);
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_assembly.add_load(Load{static_cast<LoadKind>(p_kind), p_instance ? p_instance : "",
                                                  p_set ? p_set : "", p_name,
                                                  std::vector<double>(p_values, p_values + 3), p_reference});
    });
}
torchfea_status torchfea_load_kind(const torchfea_model *p_model, size_t p_index, int32_t *p_kind)
{
    return guarded([&] {
        require(p_model && p_kind);
        std::shared_lock lock(p_model->m_mutex);
        *p_kind = static_cast<int>(p_model->m_model.m_assembly.m_loads.at(p_index).m_kind);
    });
}
torchfea_status torchfea_set_node_set(torchfea_model *p_model, const char *p_name, const int32_t *p_nodes,
                                      size_t p_count, int32_t p_delete)
{
    return guarded([&] {
        require(p_model && p_name && *p_name && (!p_count || p_nodes));
        std::unique_lock lock(p_model->m_mutex);
        auto &instance = p_model->m_model.m_assembly.m_instance;
        if (p_delete)
        {
            require(instance.node_set(p_name));
            instance.m_node_set_changes[p_name] = std::nullopt;
        }
        else
        {
            std::vector<int> nodes;
            for (size_t i = 0; i < p_count; ++i)
            {
                require(p_nodes[i] >= 0 && static_cast<size_t>(p_nodes[i]) < instance.m_part->m_nodes.size());
                nodes.push_back(p_nodes[i]);
            }
            instance.m_node_set_changes[p_name] = std::move(nodes);
        }
    });
}
torchfea_status torchfea_set_load_parameters(torchfea_model *p_model, size_t p_index, torchfea_array p_values)
{
    return guarded([&] {
        require(p_model && p_values.data);
        std::unique_lock lock(p_model->m_mutex);
        auto &values = p_model->m_model.m_assembly.m_loads.at(p_index).m_parameters;
        require(values.size() == p_values.count &&
                std::all_of(p_values.data, p_values.data + p_values.count,
                            [](double value) { return std::isfinite(value); }));
        std::copy_n(p_values.data, p_values.count, values.begin());
    });
}
torchfea_status torchfea_set_pressure(torchfea_model *p_model, size_t p_index, double p_value)
{
    return guarded([&] {
        require(p_model && std::isfinite(p_value));
        std::unique_lock lock(p_model->m_mutex);
        auto &load = p_model->m_model.m_assembly.m_loads.at(p_index);
        require(load.m_kind == LoadKind::pressure);
        load.m_parameters[0] = p_value;
    });
}
torchfea_status torchfea_get_solver_options(const torchfea_model *p_model, double *p_tolerance,
                                            int32_t *p_iterations)
{
    return guarded([&] {
        require(p_model && p_tolerance && p_iterations);
        std::shared_lock lock(p_model->m_mutex);
        *p_tolerance = p_model->m_model.m_solver.m_tolerance;
        *p_iterations = p_model->m_model.m_solver.m_max_iterations;
    });
}
torchfea_status torchfea_set_solver_options(torchfea_model *p_model, double p_tolerance, int32_t p_iterations)
{
    return guarded([&] {
        require(p_model && p_tolerance > 0 && std::isfinite(p_tolerance) && p_iterations > 0);
        std::unique_lock lock(p_model->m_mutex);
        p_model->m_model.m_solver.m_tolerance = p_tolerance;
        p_model->m_model.m_solver.m_max_iterations = p_iterations;
    });
}
torchfea_status torchfea_set_solver_device(torchfea_model *p_model, const char *p_device)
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
torchfea_status torchfea_coordinates(const torchfea_result *p_result, double *p_out, size_t p_count,
                                     size_t *p_out_count)
{
    return guarded([&] {
        require(p_result && p_out_count);
        const auto &coordinates = p_result->m_result.m_generalized_coordinates;
        require(p_out ? p_count == coordinates.size() : p_count == 0);
        *p_out_count = coordinates.size();
        if (p_out)
        {
            std::copy(coordinates.begin(), coordinates.end(), p_out);
        }
    });
}

torchfea_status torchfea_instance_name(const torchfea_model *p_model, const char **p_out)
{
    return guarded([&] {
        require(p_model && p_out);
        std::shared_lock lock(p_model->m_mutex);
        *p_out = p_model->m_model.m_assembly.m_instance.m_name.c_str();
    });
}
torchfea_status torchfea_positions(const torchfea_model *p_model, const double *p_gc, size_t p_count,
                                   double *p_out, size_t p_out_count)
{
    return guarded([&] {
        require(p_model && p_gc && p_out);
        std::shared_lock lock(p_model->m_mutex);
        const auto &assembly = p_model->m_model.m_assembly;
        const ReducedCoordinates coordinates(assembly);
        require(p_count == static_cast<size_t>(coordinates.size()) &&
                p_out_count == 3 * assembly.m_instance.m_part->m_nodes.size());
        const auto state = coordinates.evaluate(Eigen::Map<const Vector>(p_gc, p_count), false);
        const auto positions = state.m_position.contiguous();
        std::memcpy(p_out, positions.data_ptr<double>(), sizeof(double) * p_out_count);
    });
}

torchfea_status torchfea_load_result(const char *p_path, torchfea_result **p_out)
{
    return guarded([&] {
        require(p_out);
        *p_out = nullptr;
        require(p_path);
        auto result = load_result_archive(native_path(p_path));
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

torchfea_status torchfea_with_nodes(const torchfea_model *p_model, torchfea_array p_nodes,
                                    torchfea_model **p_out)
{
    return guarded([&] {
        require(p_out);
        *p_out = nullptr;
        require(p_model && (p_nodes.data || !p_nodes.count));
        std::shared_lock lock(p_model->m_mutex);
        auto model = p_model->m_model;
        auto &instance = model.m_assembly.m_instance;
        require(p_nodes.count == 3 * instance.m_part->m_nodes.size());
        auto part = std::make_shared<Part>(*instance.m_part);
        if (p_nodes.count)
            std::memcpy(part->m_nodes.data(), p_nodes.data, p_nodes.count * sizeof(double));
        instance.m_part = std::move(part);
        *p_out = new torchfea_model{std::move(model)};
    });
}
torchfea_status torchfea_result_loads(const torchfea_result *p_result, double *p_out, size_t p_count,
                                      size_t *p_size)
{
    return guarded([&] {
        require(p_result && p_size);
        const auto &loads = p_result->m_result.m_work_conditions.m_load_values;
        require(p_out ? p_count == loads.size() : !p_count);
        *p_size = loads.size();
        if (p_out)
            std::copy(loads.begin(), loads.end(), p_out);
    });
}
torchfea_status torchfea_result_load_name(const torchfea_result *p_result, size_t p_index, const char **p_out)
{
    return guarded([&] {
        require(p_result && p_out && p_index < p_result->m_result.m_work_conditions.m_load_values.size());
        const auto &names = p_result->m_result.m_work_conditions.m_load_names;
        *p_out = names.empty() ? nullptr : names.at(p_index).c_str();
    });
}
torchfea_status torchfea_get_sensitivity(const torchfea_model *p_model, torchfea_array p_gc,
                                         torchfea_objective_derivatives p_objective,
                                         torchfea_work_derivative p_work, void *p_context, double *p_out,
                                         size_t p_design_count)
{
    return guarded([&] {
        require(p_model && p_gc.data && p_objective && p_work && (p_out || !p_design_count));
        Assembly assembly;
        StaticImplicitSolver solver;
        {
            std::shared_lock lock(p_model->m_mutex);
            assembly = p_model->m_model.m_assembly;
            solver = p_model->m_model.m_solver;
        }
        const auto gc = at::tensor(at::ArrayRef<double>(p_gc.data, p_gc.count), at::kDouble);
        const auto objective_gc = at::empty_like(gc);
        const auto objective_design = at::empty({static_cast<int64_t>(p_design_count)}, at::kDouble);
        if (!p_objective(p_context, objective_gc.data_ptr<double>(), p_gc.count,
                         objective_design.data_ptr<double>(), p_design_count))
            throw std::runtime_error("Objective differentiation failed");

        const auto work_derivative = [&](const Tensor &p_adjoint) {
            auto design = at::empty_like(objective_design);
            if (!p_work(p_context, p_adjoint.const_data_ptr<double>(), p_gc.count,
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
        require(p_model && p_gc.data && p_nodes.data && (p_loads.data || !p_loads.count) && p_out);
        std::shared_lock lock(p_model->m_mutex);
        const auto &assembly = p_model->m_model.m_assembly;
        require(p_nodes.count == 3 * assembly.m_instance.m_part->m_nodes.size() &&
                p_loads.count == assembly.load_parameter_count());
        require((p_field == TORCHFEA_FORCE && p_count == p_gc.count) ||
                (p_field == TORCHFEA_DISPLACEMENT && p_count == p_nodes.count));
        at::AutoGradMode grad(p_graph || p_field == TORCHFEA_FORCE);
        auto graph = std::make_unique<torchfea_graph>();
        for (const auto array : {p_gc, p_nodes, p_loads})
        {
            auto tensor = at::empty({static_cast<int64_t>(array.count)}, at::kDouble);
            if (array.count)
                std::memcpy(tensor.data_ptr<double>(), array.data, array.count * sizeof(double));
            graph->m_inputs.push_back(tensor.set_requires_grad(p_graph || graph->m_inputs.empty()));
        }
        const auto &gc = graph->m_inputs[0];
        const auto nodes = graph->m_inputs[1].view({-1, 3});
        graph->m_output = p_field == TORCHFEA_FORCE ? assembly.assemble_force(gc, nodes, graph->m_inputs[2])
                                                    : ReducedCoordinates(assembly).displacement(gc, nodes);
        const auto values = graph->m_output.contiguous();
        std::memcpy(p_out, values.data_ptr<double>(), p_count * sizeof(double));
        if (p_graph)
            *p_graph = graph.release();
    });
}
torchfea_status torchfea_backward(const torchfea_graph *p_graph, torchfea_array p_seed, double *p_gc,
                                  double *p_nodes, double *p_loads)
{
    return guarded([&] {
        require(p_graph && p_seed.data && p_seed.count == static_cast<size_t>(p_graph->m_output.numel()));
        const auto seed = at::empty_like(p_graph->m_output).contiguous();
        std::memcpy(seed.data_ptr<double>(), p_seed.data, p_seed.count * sizeof(double));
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
void torchfea_free_graph(torchfea_graph *p_graph)
{
    delete p_graph;
}
