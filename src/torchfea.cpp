#include "torchfea.h"
#include "controller.h"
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
    size_t m_pressure_count;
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
uint32_t torchfea_abi_version(void)
{
    return TORCHFEA_ABI_VERSION;
}
const char *torchfea_error(void)
{
    return last_error.data();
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
    return guarded(
        [&]
        {
            require(p_out_model);
            *p_out_model = nullptr;
            require(p_path);
            *p_out_model =
                new torchfea_model{FEAController::from_inp(FeaInp::read(native_path(p_path)))};
        });
}
torchfea_status torchfea_load_model(const char *p_path, torchfea_model **p_out_model)
{
    return guarded(
        [&]
        {
            require(p_out_model);
            *p_out_model = nullptr;
            require(p_path);
            *p_out_model = new torchfea_model{FEAController::load_model(native_path(p_path))};
        });
}
torchfea_status torchfea_add_pressure(torchfea_model *p_model, const char *p_instance,
                                      const char *p_surface, double p_pressure, const char *p_name)
{
    return guarded(
        [&]
        {
            require(p_model && p_instance && p_surface);
            std::unique_lock lock(p_model->m_mutex);
            auto &assembly = p_model->m_model.m_assembly;
            const std::string name =
                p_name ? p_name : "pressure-" + std::to_string(assembly.m_loads.size() + 1);
            assembly.add_load({p_instance, p_surface, p_pressure, name});
        });
}
torchfea_status torchfea_fix_nodes(torchfea_model *p_model, const char *p_instance,
                                   const char *p_node_set)
{
    return guarded(
        [&]
        {
            require(p_model && p_instance && p_node_set);
            std::unique_lock lock(p_model->m_mutex);
            p_model->m_model.m_assembly.add_boundary({p_instance, p_node_set});
        });
}
torchfea_status torchfea_add_reference_point(torchfea_model *p_model, double p_x, double p_y,
                                             double p_z, int32_t *p_out_index)
{
    return guarded(
        [&]
        {
            require(p_model && p_out_index);
            std::unique_lock lock(p_model->m_mutex);
            *p_out_index = p_model->m_model.m_assembly.add_reference_point({{p_x, p_y, p_z}});
        });
}
torchfea_status torchfea_couple(torchfea_model *p_model, const char *p_instance, const char *p_node_set,
                                int32_t p_reference)
{
    return guarded(
        [&]
        {
            require(p_model && p_instance && p_node_set);
            std::unique_lock lock(p_model->m_mutex);
            p_model->m_model.m_assembly.add_constraint({p_instance, p_node_set, p_reference});
        });
}
torchfea_status torchfea_save_model(const torchfea_model *p_model, const char *p_path)
{
    return guarded(
        [&]
        {
            require(p_model && p_path);
            std::shared_lock lock(p_model->m_mutex);
            p_model->m_model.save_model(native_path(p_path));
        });
}
torchfea_status torchfea_mesh(const torchfea_model *p_model, const char *p_surface,
                              torchfea_mesh_view *p_out_view)
{
    return guarded(
        [&]
        {
            require(p_model && p_out_view);
            std::shared_lock lock(p_model->m_mutex);
            auto &part = *p_model->m_model.m_assembly.m_instance.m_part;
            torchfea_mesh_view view{};
            view.m_node_count = part.m_nodes.size();
            view.m_nodes = part.m_nodes.front().data();
            view.m_element_count = part.m_elements.m_tetrahedra.size();
            view.m_elements = part.m_elements.m_tetrahedra.front().data();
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
torchfea_status torchfea_solve(const torchfea_model *p_model, const double *p_pressures, size_t p_count,
                               double p_tolerance, bool p_keep_adjoint, const char *p_log_path,
                               torchfea_result **p_out_result)
{
    return guarded(
        [&]
        {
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
            require(p_pressures ? p_count == assembly.m_loads.size() : p_count == 0);
            for (size_t index = 0; index < p_count; ++index)
            {
                assembly.m_loads[index].m_value = p_pressures[index];
            }
            solver.m_tolerance = p_tolerance;
            std::ofstream log;
            if (p_log_path)
            {
                log.open(native_path(p_log_path));
                if (!log)
                {
                    throw std::runtime_error("Cannot open solver log");
                }
            }
            *p_out_result = new torchfea_result{
                solver.solve(assembly,
                             p_log_path ? std::optional<std::reference_wrapper<std::ostream>>(log)
                                        : std::nullopt,
                             p_keep_adjoint),
                assembly.m_loads.size()};
        });
}
torchfea_status torchfea_get_result_info(const torchfea_result *p_result,
                                         torchfea_result_info *p_out_info)
{
    return guarded(
        [&]
        {
            require(p_result && p_out_info);
            auto &result = p_result->m_result;
            *p_out_info = {result.m_displacement.size(), result.m_iterations, result.m_energy,
                           result.m_residual};
        });
}
torchfea_status torchfea_save_result(const torchfea_result *p_result, const char *p_path)
{
    return guarded(
        [&]
        {
            require(p_result && p_path);
            p_result->m_result.save(native_path(p_path));
        });
}
torchfea_status torchfea_displacement(const torchfea_result *p_result, double *p_out, size_t p_count)
{
    return guarded(
        [&]
        {
            require(p_result && p_out && p_count == 3 * p_result->m_result.m_displacement.size());
            std::memcpy(p_out, p_result->m_result.m_displacement.data(), p_count * sizeof(double));
        });
}
torchfea_status torchfea_pressure_vjp(const torchfea_result *p_result, const double *p_seed,
                                      size_t p_seed_count, double *p_out, size_t p_pressure_count)
{
    return guarded(
        [&]
        {
            require(p_result && p_seed && (p_out || !p_pressure_count) &&
                    p_seed_count == 3 * p_result->m_result.m_displacement.size() &&
                    p_pressure_count == p_result->m_pressure_count);
            std::vector<Point> seed(p_seed_count / 3);
            std::memcpy(seed.data(), p_seed, p_seed_count * sizeof(double));
            auto values = p_result->m_result.pressure_vjp(seed);
            std::copy(values.begin(), values.end(), p_out);
        });
}
