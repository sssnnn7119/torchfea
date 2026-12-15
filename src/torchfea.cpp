#include "torchfea.h"

#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"
#include "assembly/loads/body_force.h"
#include "assembly/loads/concentrate_force.h"
#include "assembly/loads/contact.h"
#include "assembly/loads/contact_self.h"
#include "assembly/loads/moment.h"
#include "assembly/loads/penalty_dof.h"
#include "assembly/loads/pressure.h"
#include "assembly/loads/single_dof_joint.h"
#include "assembly/loads/spherical_joint.h"
#include "assembly/loads/spring_rp_point.h"
#include "assembly/loads/spring_rp_rp.h"
#include "inp/inp.h"
#include "logging.h"
#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/arruda_boyce.h"
#include "part/elements/materials/gent.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/mooney_rivlin.h"
#include "part/elements/materials/neo_hookean.h"
#include "part/elements/materials/neo_hookean_lnj.h"
#include "part/elements/materials/ogden.h"
#include "part/elements/materials/yeoh.h"
#include "sensitivity/sensitivity_analyzer.h"
#include "solver/sparse_solver.h"

#ifdef TORCHFEA_ENABLE_COMPAT
#include "compat/legacy_model.h"
#endif

#ifdef TORCHFEA_ENABLE_TOPOLOGY
#include "topology/fskew_penalty.h"
#include "topology/weighted_material.h"
#endif

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

/// Resolves the current solver even after the controller replaces it.
struct torchfea_handle_static_implicit_solver
{
    torchfea::FEAController &m_controller; ///< Owner of the configured solver.
};

struct torchfea_handle_fea_controller
{
    std::shared_ptr<torchfea::FEAController> m_value;
    torchfea_handle_static_implicit_solver m_solver{*m_value}; ///< Borrowed solver view.
};

struct torchfea_handle_fea_inp
{
    torchfea::inp::FeaInp m_value;
};

struct torchfea_handle_tensor
{
    torch::Tensor m_value;
};

struct torchfea_handle_load_parameters
{
    std::shared_ptr<const torchfea::LoadParameters> m_value;
};

struct torchfea_handle_work_condition
{
    torchfea::WorkCondition m_value;
};

struct torchfea_handle_static_result
{
    torchfea::StaticResult m_value;
    std::string m_device = this->m_value.m_execution_device.str();
};

struct torchfea_handle_material_definition
{
    std::shared_ptr<const torchfea::MaterialDefinition> m_value;
};

struct torchfea_handle_element_energy_definition
{
    std::shared_ptr<const torchfea::ElementEnergyDefinition> m_value;
};

struct torchfea_handle_element_definition
{
    std::shared_ptr<const torchfea::ElementDefinition> m_value;
    std::weak_ptr<torchfea::ElementDefinition> m_editable{};
};

struct torchfea_handle_surface_definition
{
    torchfea::SurfaceDefinition m_value;
};

struct torchfea_handle_part_definition
{
    torchfea::PartDefinition m_value;
};

struct torchfea_handle_instance_definition
{
    std::shared_ptr<const torchfea::InstanceDefinition> m_value;
};

struct torchfea_handle_reference_point_definition
{
    std::shared_ptr<const torchfea::ReferencePointDefinition> m_value;
};

struct torchfea_handle_load_definition
{
    std::shared_ptr<const torchfea::LoadDefinition> m_value;
};

struct torchfea_handle_constraint_definition
{
    std::shared_ptr<const torchfea::ConstraintDefinition> m_value;
};

struct torchfea_handle_boundary_definition
{
    std::shared_ptr<const torchfea::BoundaryDefinition> m_value;
};

/// Detached CPU Jacobian blocks grouped by work condition and load.
struct torchfea_handle_jacobian
{
    std::map<std::string, std::map<std::string, torch::Tensor>> m_blocks;
};

struct torchfea_handle_system
{
    torchfea::System m_value;
};

struct torchfea_handle_sparse_solver
{
    torchfea::SparseSolver m_value;
    std::string m_backend;
};

namespace
{
    // Error reporting must also work when memory allocation fails.
    thread_local char last_error[4096]{};

    struct CallbackError : std::runtime_error
    {
        using std::runtime_error::runtime_error;
    };

    torchfea_status fail(const torchfea_status p_status, const char *p_message) noexcept
    {
        std::snprintf(last_error, sizeof(last_error), "%s", p_message);
        return p_status;
    }

    template <class F> torchfea_status invoke_api(F &&p_action) noexcept
    {
        last_error[0] = '\0';
        try
        {
            p_action();
            last_error[0] = '\0';
            return TORCHFEA_OK;
        }
        catch (const CallbackError &error)
        {
            return fail(TORCHFEA_CALLBACK_ERROR, error.what());
        }
        catch (const std::bad_alloc &error)
        {
            return fail(TORCHFEA_OUT_OF_MEMORY, error.what());
        }
        catch (const std::invalid_argument &error)
        {
            return fail(TORCHFEA_INVALID_ARGUMENT, error.what());
        }
        catch (const std::out_of_range &error)
        {
            return fail(TORCHFEA_OUT_OF_RANGE, error.what());
        }
        catch (const std::ios_base::failure &error)
        {
            return fail(TORCHFEA_IO_ERROR, error.what());
        }
        catch (const std::filesystem::filesystem_error &error)
        {
            return fail(TORCHFEA_IO_ERROR, error.what());
        }
        catch (const c10::Error &error)
        {
            return fail(TORCHFEA_RUNTIME_ERROR, error.what_without_backtrace());
        }
        catch (const std::exception &error)
        {
            return fail(TORCHFEA_RUNTIME_ERROR, error.what());
        }
        catch (...)
        {
            return fail(TORCHFEA_RUNTIME_ERROR, "Unknown C++ exception.");
        }
    }

    void require(const bool p_valid, const char *p_message)
    {
        if (!p_valid)
        {
            throw std::invalid_argument(p_message);
        }
    }

    template <class T> T &required(T *p_value)
    {
        require(p_value != nullptr, "A required pointer is NULL.");
        return *p_value;
    }

    template <class T, class F> torchfea_status output(T *p_out, F &&p_action) noexcept
    {
        return invoke_api(
            [&]
            {
                required(p_out) = T{};
                *p_out = p_action();
            });
    }

    /// Borrows a child component, preserving its const qualification at the C boundary.
    /// @param[out] p_out Borrowed handle, NULL if the lookup fails.
    /// @param[in] p_lookup Returns a reference owned by the parent component.
    /// @return Status of the lookup.
    template <class T, class F> torchfea_status output_view(T **p_out, F p_lookup)
    {
        return output(p_out, [&] { return reinterpret_cast<T *>(&p_lookup()); });
    }

    /// @param[out] p_out_start First RGC index, zero on failure.
    /// @param[out] p_out_end Exclusive RGC end, zero on failure.
    /// @param[in] p_action Retrieves the requested coordinate range.
    /// @return Status of the checked slice lookup.
    template <class F> torchfea_status output_slice(int64_t *p_out_start, int64_t *p_out_end, F &&p_action) noexcept
    {
        return invoke_api(
            [&]
            {
                if (p_out_start)
                {
                    *p_out_start = 0;
                }
                if (p_out_end)
                {
                    *p_out_end = 0;
                }
                require(p_out_start && p_out_end && p_out_start != p_out_end, "Expected two distinct output slots.");
                std::tie(*p_out_start, *p_out_end) = p_action();
            });
    }

    torchfea::ElementDefinition &editable_block(torchfea_handle_element_definition *p_element)
    {
        auto &handle = required(p_element);
        require(handle.m_value.use_count() == 1, "Cannot mutate a shared block.");
        const auto block = handle.m_editable.lock();
        require(bool(block), "Cannot mutate a borrowed block definition.");
        return *block;
    }

#ifndef TORCHFEA_ENABLE_TOPOLOGY
    // Keep the C ABI loadable in builds that omit the optional module.
    torchfea_status topology_disabled()
    {
        return fail(TORCHFEA_RUNTIME_ERROR, "TorchFEA was built without topology support.");
    }

    template <class T> torchfea_status topology_disabled(T **p_out)
    {
        if (p_out)
        {
            *p_out = nullptr;
        }
        return topology_disabled();
    }
#endif

    // Borrowed handles are opaque round trips of native addresses. They never own the target.
    template <class T, class Handle> T &borrow(Handle *p_view)
    {
        return required(reinterpret_cast<T *>(p_view));
    }

    /// Reads a specific definition or parameter type from an owning family handle.
    /// @tparam T Concrete record required by this C function.
    /// @tparam H Family handle retaining the record.
    /// @param[in] p_handle Live caller-owned handle.
    /// @return Record borrowed for the duration of the call.
    template <class T, class H> const T &read_record(const H *p_handle)
    {
        return dynamic_cast<const T &>(*required(p_handle).m_value);
    }

    /// Reads a specific constitutive law from a borrowed material view.
    /// @tparam T Concrete material required by this C function.
    /// @param[in] p_view Live material owned by an element or another material.
    /// @return Material borrowed for the duration of the call.
    template <class T> const T &material_view(const torchfea_handle_materials_base *p_view)
    {
        return dynamic_cast<const T &>(borrow<const torchfea::MaterialsBase>(p_view));
    }

    const char *name(const char *p_name)
    {
        require(p_name && *p_name, "Expected a nonempty name or path.");
        return p_name;
    }

    std::filesystem::path path(const char *p_path)
    {
        const std::string_view text(name(p_path));
        return std::filesystem::path(std::u8string(text.begin(), text.end()));
    }

    std::vector<std::string> names(const char *const *p_names, const size_t p_count)
    {
        require(p_names || !p_count, "Missing name array.");
        std::vector<std::string> result;
        for (size_t i = 0; i < p_count; ++i)
        {
            result.emplace_back(name(p_names[i]));
        }
        return result;
    }

    std::vector<torch::Device> devices(const char *const *p_devices, const size_t p_count)
    {
        std::vector<torch::Device> result;
        for (const auto &device : names(p_devices, p_count))
        {
            result.emplace_back(device);
        }
        return result;
    }

    torchfea_static_options static_options(const torchfea::StaticOptions &p_value, const char *const *p_devices,
                                           const size_t p_count)
    {
        return torchfea_static_options{p_value.m_maximum_iteration,
                                       p_value.m_tolerance,
                                       p_value.m_initial_increment,
                                       p_value.m_minimum_increment,
                                       p_value.m_maximum_increment,
                                       p_value.m_cutback_factor,
                                       p_value.m_growth_factor,
                                       p_value.m_maximum_cutbacks,
                                       p_value.m_maximum_step_length,
                                       p_devices,
                                       p_count};
    }

    torchfea::StaticOptions options(const torchfea_static_options *p_options)
    {
        torchfea::StaticOptions result;
        if (p_options)
        {
            result.m_maximum_iteration = p_options->m_maximum_iteration;
            result.m_tolerance = p_options->m_tolerance;
            result.m_initial_increment = p_options->m_initial_increment;
            result.m_minimum_increment = p_options->m_minimum_increment;
            result.m_maximum_increment = p_options->m_maximum_increment;
            result.m_cutback_factor = p_options->m_cutback_factor;
            result.m_growth_factor = p_options->m_growth_factor;
            result.m_maximum_cutbacks = p_options->m_maximum_cutbacks;
            result.m_maximum_step_length = p_options->m_maximum_step_length;
            result.m_worker_devices = devices(p_options->m_worker_devices, p_options->m_worker_count);
        }
        return result;
    }

    const torch::Tensor &tensor(const torchfea_handle_tensor *p_tensor)
    {
        return required(p_tensor).m_value;
    }

    /// Reads floating-point deformation gradients for a solid or material query.
    /// @param[in] p_F Borrowed tensor with element and quadrature axes.
    /// @return Validated tensor on the caller's device.
    const torch::Tensor &deformation_gradients(const torchfea_handle_tensor *p_F)
    {
        const auto &F = tensor(p_F);
        require(F.layout() == torch::kStrided && F.is_floating_point() && F.dim() == 4 && F.size(2) == 3 &&
                    F.size(3) == 3,
                "Expected floating-point deformation gradients [row,q,3,3].");
        return F;
    }

    /// Converts a single C API guess to the root names of the configured solver.
    /// @param[in] p_solver Solver defining the work-condition tree.
    /// @param[in] p_gc0 Shared displacement vector, or NULL to start all roots at zero.
    /// @return Named initial displacements sharing the caller's tensor storage.
    torchfea::InitialGC initial_gc(const torchfea::StaticImplicitSolver &p_solver, const torchfea_handle_tensor *p_gc0)
    {
        torchfea::InitialGC guesses;
        if (p_gc0)
        {
            const auto &gc = tensor(p_gc0);
            for (size_t i = 0; i < p_solver.get_step_count(); ++i)
            {
                const auto &step = p_solver.get_step_name(i);
                if (!p_solver.get_parent(step))
                {
                    guesses.emplace(step, gc);
                }
            }
        }
        return guesses;
    }

    /// Reads named initial displacements from parallel C arrays.
    /// @param[in] p_names Root work-condition names.
    /// @param[in] p_values Initial displacement handles in the same order.
    /// @param[in] p_count Number of entries in each array.
    /// @return Initial displacements keyed by root name.
    torchfea::InitialGC initial_gc(const char *const *p_names, const torchfea_handle_tensor *const *p_values,
                                   const size_t p_count)
    {
        require(!p_count || (p_names && p_values), "Missing initial GC names or values.");
        torchfea::InitialGC guesses;
        for (size_t i = 0; i < p_count; ++i)
        {
            require(guesses.emplace(name(p_names[i]), tensor(p_values[i])).second, "Duplicate initial GC name.");
        }
        return guesses;
    }

    torchfea_handle_tensor *owned(torch::Tensor p_value)
    {
        require(p_value.defined(), "No tensor is available for this state.");
        return new torchfea_handle_tensor{std::move(p_value)};
    }

    /// Publishes related tensor handles together after all allocations succeed.
    /// @param[out] p_outputs Required distinct slots, set to NULL on failure.
    /// @param[in] p_read Returns the tensors in output order.
    /// @param[in] p_optional_last Allow an omitted tangent in the last slot.
    /// @return Status of the snapshot query.
    template <size_t N, class F>
    torchfea_status output_tensors(const std::array<torchfea_handle_tensor **, N> &p_outputs, F p_read,
                                   const bool p_optional_last = false)
    {
        return invoke_api(
            [&]
            {
                for (auto slot : p_outputs)
                {
                    if (slot)
                    {
                        *slot = nullptr;
                    }
                }
                for (size_t i = 0; i < N; ++i)
                {
                    const auto first = p_outputs.begin();
                    require(p_outputs[i] && std::find(first, first + i, p_outputs[i]) == first + i,
                            "Expected distinct tensor output slots.");
                }
                auto values = p_read();
                std::array<std::unique_ptr<torchfea_handle_tensor>, N> handles;
                for (size_t i = 0; i < N; ++i)
                {
                    if (p_optional_last && i + 1 == N && !values[i].defined())
                    {
                        continue;
                    }
                    handles[i].reset(owned(std::move(values[i])));
                }
                for (size_t i = 0; i < N; ++i)
                {
                    *p_outputs[i] = handles[i].release();
                }
            });
    }

    template <class T>
    torchfea_handle_tensor *copy_tensor(const T *p_data, const size_t p_count, const int64_t *p_shape,
                                        const size_t p_rank, const torch::ScalarType p_type)
    {
        require(p_rank <= 64 && (p_shape || !p_rank), "Invalid tensor rank or shape.");
        require(p_data || !p_count, "Missing tensor data.");
        size_t count = 1;
        for (size_t i = 0; i < p_rank; ++i)
        {
            require(p_shape[i] >= 0 && (!count || static_cast<uint64_t>(p_shape[i]) <=
                                                      std::numeric_limits<size_t>::max() / sizeof(T) / count),
                    "Invalid tensor shape.");
            count *= static_cast<size_t>(p_shape[i]);
        }
        require(count == p_count, "Tensor shape does not match the supplied element count.");
        auto value = torch::empty(at::IntArrayRef(p_shape, p_rank), p_type);
        if (count)
        {
            std::memcpy(value.data_ptr<T>(), p_data, count * sizeof(T));
        }
        return owned(std::move(value));
    }

    std::vector<int64_t> indices(const int64_t *p_data, const size_t p_count)
    {
        require(p_count <= std::vector<int64_t>().max_size(), "Index count exceeds container capacity.");
        if (!p_count)
        {
            return {};
        }
        require(p_data, "Missing index data.");
        return {p_data, p_data + p_count};
    }

    template <class T> const char *entry_name(const T &p_entries, const size_t p_index)
    {
        if (p_index >= p_entries.size())
        {
            throw std::out_of_range("Name index out of range.");
        }
        return std::next(p_entries.begin(), p_index)->first.c_str();
    }

    template <class T>
    torchfea_handle_element_definition *element_definition(const int64_t *p_connectivity, const size_t p_size,
                                                           const torchfea_handle_material_definition *p_material)
    {
        constexpr size_t width = T::Model::m_num_nodes_per_elem;
        require(p_size <= std::vector<int64_t>().max_size() && p_size && p_size % width == 0 && p_connectivity,
                "Expected complete connectivity rows.");
        const auto material = p_material ? p_material->m_value : nullptr;
        std::vector<std::vector<int64_t>> rows;
        rows.reserve(p_size / width);
        for (size_t offset = 0; offset < p_size; offset += width)
        {
            rows.emplace_back(p_connectivity + offset, p_connectivity + offset + width);
        }
        auto block = std::make_shared<T>(std::move(rows), material);
        return new torchfea_handle_element_definition{block, block};
    }

    void check_callback(const torchfea_status p_status, const char *p_message)
    {
        if (p_status != TORCHFEA_OK)
        {
            throw CallbackError(last_error[0] ? std::string(p_message) + " " + last_error : p_message);
        }
    }

    torchfea_handle_tensor *differentiate(const torchfea::StaticSensitivityAnalyzer &p_analyzer,
                                          const std::vector<std::string> &p_steps,
                                          const std::vector<std::string> *p_loads, const torch::Tensor &p_design,
                                          const torchfea_apply_design p_apply, const torchfea_objective p_objective,
                                          void *p_context)
    {
        require(p_apply && p_objective, "Both sensitivity callbacks are required.");
        const auto apply = [&](torchfea::AssemblyDefinition &p_definition, const torch::Tensor &p_leaf)
        {
            const torchfea_handle_tensor design{p_leaf};
            check_callback(
                p_apply(reinterpret_cast<torchfea_handle_assembly_definition *>(&p_definition), &design, p_context),
                "Design callback failed.");
        };
        const auto objective = [&](const std::map<std::string, torchfea::StaticSensitivityState> &p_states)
        {
            std::vector<const torchfea_handle_static_sensitivity_state *> states;
            states.reserve(p_steps.size());
            for (const auto &step : p_steps)
            {
                states.push_back(
                    reinterpret_cast<const torchfea_handle_static_sensitivity_state *>(&p_states.at(step)));
            }
            torchfea_handle_tensor *result = nullptr;
            const auto status = p_objective(states.data(), states.size(), p_context, &result);
            const std::unique_ptr<torchfea_handle_tensor> owner(result);
            check_callback(status, "Objective callback failed.");
            if (!owner)
            {
                throw CallbackError("Objective callback returned no tensor.");
            }
            return owner->m_value;
        };
        if (p_loads)
        {
            return owned(p_analyzer.get_jacobian_sensitivity(p_steps, *p_loads, p_design, apply, objective));
        }
        return owned(p_analyzer.get_sensitivity(p_steps, p_design, apply, objective));
    }
    /// Borrows a model whose geometry is ready for direct evaluation.
    /// @param[in] p_view Assembly handle owned by a controller or an analysis callback.
    /// @return Prepared assembly for the duration of the call.
    const torchfea::Assembly &prepared_assembly(const torchfea_handle_assembly *p_view)
    {
        const auto &model = borrow<const torchfea::Assembly>(p_view);
        require(model.is_prepared(), "Call Assembly_prepare before numerical evaluation.");
        return model;
    }

    /// Checks the full displacement size before accessing a member's coordinates.
    /// @param[in] p_member Member receiving full assembly coordinates.
    /// @param[in] p_rgc Input tensor borrowed for this call.
    /// @param[in] p_evaluate Whether to require prepared integration data.
    /// @return Displacements on the component device.
    torch::Tensor displacements(const torchfea::AssemblyMember &p_member, const torchfea_handle_tensor *p_rgc,
                                const bool p_evaluate = true)
    {
        const auto owner = p_member.get_parent().lock();
        require(owner && (!p_evaluate || owner->is_prepared()), "Call Assembly_prepare before numerical evaluation.");
        const auto &rgc = tensor(p_rgc);
        require(rgc.layout() == torch::kStrided && rgc.dim() == 1 && rgc.scalar_type() == torch::kDouble &&
                    static_cast<uint64_t>(rgc.numel()) == owner->get_num_rgc_dofs(),
                "Expected a flat float64 RGC vector for the entire assembly.");
        return rgc.to(p_member.get_device());
    }

    /// Borrows an element only after all components have been prepared successfully.
    /// @param[in] p_view Solid block in a live assembly.
    /// @return Prepared block for geometry queries and component evaluation.
    const torchfea::Element3D &prepared_solid(const torchfea_handle_element_3d *p_view)
    {
        const auto &block = borrow<const torchfea::Element3D>(p_view);
        const auto part = block.get_parent().lock();
        const auto owner = part->get_parent().lock();
        require(owner && owner->is_prepared(), "Call Assembly_prepare before numerical evaluation.");
        return block;
    }

    /// Checks the node selection shared by placement and RGC queries.
    /// @param[in] p_instance Placement defining the admissible node range.
    /// @param[in] p_indices Part-local rows in caller order.
    void check_instance_node_indices(const torchfea::Instance &p_instance, const torch::Tensor &p_indices)
    {
        require(p_indices.layout() == torch::kStrided && p_indices.dim() == 1 &&
                    p_indices.scalar_type() == torch::kLong,
                "Expected a flat int64 node selection.");
        const auto count = p_instance.get_part().get_node_count();
        if (((p_indices < 0) | (p_indices >= count)).any().item<bool>())
        {
            throw std::out_of_range("Node index outside the instance.");
        }
    }

} // namespace

extern "C"
{
// Errors and logging

const char *torchfea_function_Error_get_last_error(void)
{
    return last_error;
}

torchfea_status torchfea_function_Logging_enable_logging(const torchfea_log_level p_level, const char *p_path,
                                                         const torchfea_log_level p_file_level)
{
    return invoke_api(
        [&]
        {
            require(p_level >= TORCHFEA_LOG_DEBUG && p_level <= TORCHFEA_LOG_ERROR &&
                        p_file_level >= TORCHFEA_LOG_DEBUG && p_file_level <= TORCHFEA_LOG_ERROR,
                    "Invalid logging level.");
            std::optional<std::filesystem::path> file;
            if (p_path)
            {
                file = path(p_path);
                if (file->has_parent_path())
                {
                    std::filesystem::create_directories(file->parent_path());
                }
            }
            torchfea::enable_logging(static_cast<torchfea::LogLevel>(p_level), file,
                                     static_cast<torchfea::LogLevel>(p_file_level));
        });
}

// Tensor ownership, exchange and operations

torchfea_status torchfea_create_Tensor(const double *p_data, const size_t p_count, const int64_t *p_shape,
                                       const size_t p_rank, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return copy_tensor(p_data, p_count, p_shape, p_rank, torch::kDouble); });
}

torchfea_status torchfea_function_Tensor_get_shape(const torchfea_handle_tensor *p_tensor, const int64_t **p_out_shape,
                                                   size_t *p_out_rank)
{
    return invoke_api(
        [&]
        {
            if (p_out_shape)
            {
                *p_out_shape = nullptr;
            }
            if (p_out_rank)
            {
                *p_out_rank = 0;
            }
            require(p_out_shape && p_out_rank, "Missing tensor shape outputs.");
            const auto &value = tensor(p_tensor);
            *p_out_rank = value.dim();
            *p_out_shape = value.dim() ? value.sizes().data() : nullptr;
        });
}

torchfea_status torchfea_function_Tensor_copy_to_cpu(const torchfea_handle_tensor *p_tensor, double *p_out_data,
                                                     const size_t p_capacity)
{
    return invoke_api(
        [&]
        {
            const auto &value = tensor(p_tensor);
            const auto count = static_cast<size_t>(value.numel());
            require(p_capacity >= count && (p_out_data || !count), "Insufficient tensor output capacity.");
            if (count)
            {
                const auto cpu = value.detach().to(torch::kCPU, torch::kDouble).contiguous();
                std::memcpy(p_out_data, cpu.data_ptr<double>(), count * sizeof(double));
            }
        });
}

torchfea_status torchfea_function_Tensor_select(const torchfea_handle_tensor *p_tensor, const int64_t p_dim,
                                                const int64_t p_index, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).select(p_dim, p_index)); });
}

torchfea_status torchfea_function_Tensor_sum(const torchfea_handle_tensor *p_tensor,
                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).sum()); });
}

torchfea_status torchfea_function_Tensor_square(const torchfea_handle_tensor *p_tensor,
                                                torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).square()); });
}

torchfea_status torchfea_function_Tensor_add(const torchfea_handle_tensor *p_tensor,
                                             const torchfea_handle_tensor *p_other,
                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).add(tensor(p_other))); });
}

torchfea_status torchfea_function_Tensor_mul(const torchfea_handle_tensor *p_tensor,
                                             const torchfea_handle_tensor *p_other,
                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).mul(tensor(p_other))); });
}

torchfea_status torchfea_function_Tensor_from_aten(void *p_aten, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      auto *source = static_cast<torch::Tensor *>(p_aten);
                      auto *result = owned(required(source));
                      delete source;
                      return result;
                  });
}

torchfea_status torchfea_function_Tensor_to_aten(const torchfea_handle_tensor *p_tensor, void **p_out_aten)
{
    return output(p_out_aten, [&] { return new torch::Tensor(tensor(p_tensor)); });
}

torchfea_status torchfea_function_Tensor_to(const torchfea_handle_tensor *p_tensor, const char *p_device,
                                            torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor, [&]
        { return owned(tensor(p_tensor).to(p_device ? torch::Device(name(p_device)) : torch::Device(torch::kCPU))); });
}

torchfea_status torchfea_function_Tensor_slice(const torchfea_handle_tensor *p_tensor, const int64_t p_dim,
                                               const int64_t p_start, const int64_t p_end,
                                               torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).slice(p_dim, p_start, p_end)); });
}

torchfea_status torchfea_function_Tensor_reshape(const torchfea_handle_tensor *p_tensor, const int64_t *p_shape,
                                                 const size_t p_rank, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).reshape(indices(p_shape, p_rank))); });
}

torchfea_status torchfea_function_Tensor_copy_indices_to_cpu(const torchfea_handle_tensor *p_tensor,
                                                             int64_t *p_destination, const size_t p_capacity)
{
    return invoke_api(
        [&]
        {
            const auto &value = tensor(p_tensor);
            require(value.scalar_type() == torch::kLong, "Expected int64 indices.");
            const auto count = static_cast<size_t>(value.numel());
            require(p_capacity >= count && (p_destination || !count), "Insufficient index output capacity.");
            if (count)
            {
                const auto cpu = value.cpu().contiguous();
                std::memcpy(p_destination, cpu.data_ptr<int64_t>(), count * sizeof(int64_t));
            }
        });
}

torchfea_status torchfea_function_Tensor_from_indices(const int64_t *p_data, const size_t p_count,
                                                      const int64_t *p_shape, const size_t p_rank,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return copy_tensor(p_data, p_count, p_shape, p_rank, torch::kLong); });
}

torchfea_status torchfea_function_Tensor_get_numel(const torchfea_handle_tensor *p_tensor, size_t *p_out_count)
{
    return output(p_out_count, [&] { return static_cast<size_t>(tensor(p_tensor).numel()); });
}

torchfea_status torchfea_function_Tensor_get_requires_grad(const torchfea_handle_tensor *p_tensor,
                                                           int32_t *p_out_enabled)
{
    return output(p_out_enabled, [&] { return tensor(p_tensor).requires_grad(); });
}

void torchfea_destroy_Tensor(torchfea_handle_tensor *p_handle)
{
    delete p_handle;
}

void torchfea_destroy_AtenTensor(void *p_handle)
{
    delete static_cast<torch::Tensor *>(p_handle);
}

// Input decks

torchfea_status torchfea_function_FeaInp_from_inp(const char *p_path, torchfea_handle_fea_inp **p_out_inp)
{
    return output(p_out_inp,
                  [&] { return new torchfea_handle_fea_inp{torchfea::inp::FeaInp::from_inp(path(p_path))}; });
}

torchfea_status torchfea_function_FeaInp_to_part(const torchfea_handle_fea_inp *p_inp, const char *p_name,
                                                 torchfea_handle_part_definition **p_out_part)
{
    return output(p_out_part,
                  [&] { return new torchfea_handle_part_definition{required(p_inp).m_value.to_part(name(p_name))}; });
}

torchfea_status torchfea_function_FeaInp_to_controller(const torchfea_handle_fea_inp *p_inp,
                                                       const int32_t p_create_instance,
                                                       torchfea_handle_fea_controller **p_out_controller)
{
    return output(p_out_controller,
                  [&]
                  {
                      require(p_create_instance == 0 || p_create_instance == 1, "Expected zero or one.");
                      return new torchfea_handle_fea_controller{
                          required(p_inp).m_value.to_controller(p_create_instance != 0)};
                  });
}

torchfea_status torchfea_function_FeaInp_from_controller(const torchfea_handle_fea_controller *p_controller,
                                                         torchfea_handle_fea_inp **p_out_inp)
{
    return output(p_out_inp,
                  [&]
                  {
                      return new torchfea_handle_fea_inp{
                          torchfea::inp::FeaInp::from_controller(*required(p_controller).m_value)};
                  });
}

torchfea_status torchfea_function_FeaInp_to_inp(const torchfea_handle_fea_inp *p_inp, const char *p_path)
{
    return invoke_api([&] { required(p_inp).m_value.to_inp(path(p_path)); });
}

torchfea_status torchfea_function_FeaInp_from_controller_with_options(
    const torchfea_handle_fea_controller *p_controller, const int32_t p_nlgeom, const double p_initial_increment,
    const double p_minimum_increment, const double p_maximum_increment, const int64_t p_maximum_increments,
    const int32_t p_native_interactions, torchfea_handle_fea_inp **p_out_inp)
{
    return output(p_out_inp,
                  [&]
                  {
                      require((p_nlgeom == 0 || p_nlgeom == 1) &&
                                  (p_native_interactions == 0 || p_native_interactions == 1),
                              "Expected zero or one for INP flags.");
                      return new torchfea_handle_fea_inp{torchfea::inp::FeaInp::from_controller(
                          *required(p_controller).m_value, p_nlgeom != 0, p_initial_increment, p_minimum_increment,
                          p_maximum_increment, p_maximum_increments, p_native_interactions != 0)};
                  });
}

void torchfea_destroy_FeaInp(torchfea_handle_fea_inp *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_Element3DDefinition_add_energy(
    torchfea_handle_element_definition *p_element, const torchfea_handle_element_energy_definition *p_energy,
    const char *p_name)
{
    return invoke_api(
        [&]
        {
            auto &block = dynamic_cast<torchfea::Element3DDefinition &>(editable_block(p_element));
            block.add_energy(required(p_energy).m_value, name(p_name));
        });
}

torchfea_status torchfea_function_Element3DDefinition_delete_energy(torchfea_handle_element_definition *p_element,
                                                                    const char *p_name)
{
    return invoke_api(
        [&]
        {
            auto &block = dynamic_cast<torchfea::Element3DDefinition &>(editable_block(p_element));
            if (!block.delete_energy(name(p_name)))
            {
                throw std::out_of_range("Unknown element energy.");
            }
        });
}

torchfea_status torchfea_function_Element3DDefinition_get_energy_count(
    const torchfea_handle_element_definition *p_element, size_t *p_out_count)
{
    return output(p_out_count,
                  [&]
                  {
                      const auto &block = read_record<torchfea::Element3DDefinition>(p_element);
                      return block.get_energies().size();
                  });
}

torchfea_status torchfea_function_Element3DDefinition_get_energy_name(
    const torchfea_handle_element_definition *p_element, size_t p_index, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      const auto &block = read_record<torchfea::Element3DDefinition>(p_element);
                      return entry_name(block.get_energies(), p_index);
                  });
}

torchfea_status torchfea_function_Element3DDefinition_get_energy(
    const torchfea_handle_element_definition *p_element, const char *p_name,
    torchfea_handle_element_energy_definition **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &block = read_record<torchfea::Element3DDefinition>(p_element);
                      return new torchfea_handle_element_energy_definition{block.get_energies().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_ElementEnergyDefinition_get_type(
    const torchfea_handle_element_energy_definition *p_definition, const char **p_out_type)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
#else
    return topology_disabled(p_out_type);
#endif
}

void torchfea_destroy_ElementEnergyDefinition(torchfea_handle_element_energy_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_Element3D_get_energy(torchfea_handle_element_3d *p_element, const char *p_name,
                                                       torchfea_handle_element_energy **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<torchfea::Element3D>(p_element).get_energy(name(p_name)); });
}

torchfea_status torchfea_function_Element3D_get_const_energy(const torchfea_handle_element_3d *p_element,
                                                             const char *p_name,
                                                             const torchfea_handle_element_energy **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Element3D>(p_element).get_energy(name(p_name)); });
}

torchfea_status torchfea_function_ElementEnergy_get_potential_energy(const torchfea_handle_element_energy *p_component,
                                                                     const torchfea_handle_tensor *p_u,
                                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::ElementEnergy>(p_component);
                      return owned(component.get_potential_energy(tensor(p_u)));
                  });
}

torchfea_status torchfea_function_ElementEnergy_get_force_and_tangent(const torchfea_handle_element_energy *p_component,
                                                                      const torchfea_handle_tensor *p_u,
                                                                      int32_t p_tangent,
                                                                      torchfea_handle_tensor **p_out_force,
                                                                      torchfea_handle_tensor **p_out_tangent)
{
    return output_tensors(
        std::array{p_out_force, p_out_tangent},
        [&]
        {
            const auto &component = borrow<const torchfea::ElementEnergy>(p_component);
            auto [force, tangent] = component.get_force_and_tangent(tensor(p_u), p_tangent != 0);
            return std::array{std::move(force), p_tangent ? std::move(tangent) : torch::Tensor{}};
        },
        !p_tangent);
}

torchfea_status torchfea_create_WeightedMaterialDefinition(const torchfea_handle_material_definition *p_material,
                                                           const torchfea_handle_tensor *p_material_ratio,
                                                           torchfea_handle_material_definition **p_out_material)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          std::make_shared<torchfea::topology::WeightedMaterialDefinition>(
                              required(p_material).m_value,
                              torchfea::topology::WeightedMaterialParameters(tensor(p_material_ratio)))};
                  });
#else
    return topology_disabled(p_out_material);
#endif
}

torchfea_status torchfea_function_WeightedMaterialDefinition_get_material(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_material_definition **p_out_material)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_material,
                  [&]
                  {
                      const auto &definition =
                          read_record<torchfea::topology::WeightedMaterialDefinition>(p_definition);
                      return new torchfea_handle_material_definition{definition.m_material_def};
                  });
#else
    return topology_disabled(p_out_material);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_material(torchfea_handle_materials_base *p_material,
                                                                torchfea_handle_materials_base **p_out_view)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output_view(p_out_view,
                       [&]() -> auto &
                       {
                           return dynamic_cast<torchfea::topology::WeightedMaterial &>(
                                      borrow<torchfea::MaterialsBase>(p_material))
                               .get_material();
                       });
#else
    return topology_disabled(p_out_view);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_const_material(const torchfea_handle_materials_base *p_material,
                                                                      const torchfea_handle_materials_base **p_out_view)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output_view(p_out_view, [&]() -> auto &
                       { return material_view<torchfea::topology::WeightedMaterial>(p_material).get_material(); });
#else
    return topology_disabled(p_out_view);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_volume_fraction(const torchfea_handle_materials_base *p_material,
                                                                       const torchfea_handle_tensor *p_density,
                                                                       torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &material = material_view<torchfea::topology::WeightedMaterial>(p_material);
                      return owned(material.get_volume_fraction(tensor(p_density)));
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_create_FSkewPenaltyDefinition(const torchfea_handle_tensor *p_penalty_factor,
                                                       torchfea_handle_element_energy_definition **p_out_energy)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_energy,
                  [&]
                  {
                      return new torchfea_handle_element_energy_definition{
                          std::make_shared<torchfea::topology::FSkewPenaltyDefinition>(
                              torchfea::topology::FSkewPenaltyParameters(tensor(p_penalty_factor)))};
                  });
#else
    return topology_disabled(p_out_energy);
#endif
}

torchfea_status torchfea_function_WeightedMaterialDefinition_get_material_ratio(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = read_record<torchfea::topology::WeightedMaterialDefinition>(p_definition);
                      return owned(record.m_parameters.m_material_ratio.clone());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_parameters(const torchfea_handle_materials_base *p_material,
                                                                  torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = material_view<torchfea::topology::WeightedMaterial>(p_material);
                      return owned(record.get_parameters().m_material_ratio);
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_material_ratio(const torchfea_handle_materials_base *p_material,
                                                                      torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = material_view<torchfea::topology::WeightedMaterial>(p_material);
                      return owned(record.get_material_ratio());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_set_parameters(torchfea_handle_materials_base *p_material,
                                                                  const torchfea_handle_tensor *p_material_ratio)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return invoke_api(
        [&]
        {
            dynamic_cast<torchfea::topology::WeightedMaterial &>(borrow<torchfea::MaterialsBase>(p_material))
                .set_parameters(torchfea::topology::WeightedMaterialParameters(tensor(p_material_ratio)));
        });
#else
    return topology_disabled();
#endif
}

torchfea_status torchfea_function_FSkewPenaltyDefinition_get_penalty_factor(
    const torchfea_handle_element_energy_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = read_record<torchfea::topology::FSkewPenaltyDefinition>(p_definition);
                      return owned(record.m_parameters.m_penalty_factor.clone());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_FSkewPenalty_get_parameters(const torchfea_handle_element_energy *p_energy,
                                                              torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = dynamic_cast<const torchfea::topology::FSkewPenalty &>(
                          borrow<const torchfea::ElementEnergy>(p_energy));
                      return owned(record.get_parameters().m_penalty_factor);
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_FSkewPenalty_get_penalty_factor(const torchfea_handle_element_energy *p_energy,
                                                                  torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = dynamic_cast<const torchfea::topology::FSkewPenalty &>(
                          borrow<const torchfea::ElementEnergy>(p_energy));
                      return owned(record.get_penalty_factor());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_FSkewPenalty_set_parameters(torchfea_handle_element_energy *p_energy,
                                                              const torchfea_handle_tensor *p_penalty_factor)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return invoke_api(
        [&]
        {
            dynamic_cast<torchfea::topology::FSkewPenalty &>(borrow<torchfea::ElementEnergy>(p_energy))
                .set_parameters(torchfea::topology::FSkewPenaltyParameters(tensor(p_penalty_factor)));
        });
#else
    return topology_disabled();
#endif
}

// Materials and solid elements

torchfea_status torchfea_create_LinearElasticDefinition(const torchfea_handle_tensor *p_young,
                                                        const torchfea_handle_tensor *p_poisson,
                                                        torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          std::make_shared<torchfea::LinearElasticDefinition>(
                              torchfea::LinearElasticParameters(tensor(p_young), tensor(p_poisson)))};
                  });
}

torchfea_status torchfea_create_NeoHookeanDefinition(const torchfea_handle_tensor *p_mu,
                                                     const torchfea_handle_tensor *p_kappa,
                                                     torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::NeoHookeanDefinition>(
                          torchfea::NeoHookeanParameters(tensor(p_mu), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_NeoHookeanLnJDefinition(const torchfea_handle_tensor *p_mu,
                                                        const torchfea_handle_tensor *p_kappa,
                                                        torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          std::make_shared<torchfea::NeoHookeanLnJDefinition>(
                              torchfea::NeoHookeanLnJParameters(tensor(p_mu), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_MooneyRivlinDefinition(const torchfea_handle_tensor *p_c10,
                                                       const torchfea_handle_tensor *p_c01,
                                                       const torchfea_handle_tensor *p_kappa,
                                                       torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::MooneyRivlinDefinition>(
                          torchfea::MooneyRivlinParameters(tensor(p_c10), tensor(p_c01), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_YeohDefinition(const torchfea_handle_tensor *p_c1, const torchfea_handle_tensor *p_c2,
                                               const torchfea_handle_tensor *p_c3,
                                               const torchfea_handle_tensor *p_kappa,
                                               torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::YeohDefinition>(
                          torchfea::YeohParameters(tensor(p_c1), tensor(p_c2), tensor(p_c3), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_GentDefinition(const torchfea_handle_tensor *p_mu, const torchfea_handle_tensor *p_Jm,
                                               const torchfea_handle_tensor *p_kappa,
                                               torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::GentDefinition>(
                          torchfea::GentParameters(tensor(p_mu), tensor(p_Jm), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_ArrudaBoyceDefinition(const torchfea_handle_tensor *p_mu,
                                                      const torchfea_handle_tensor *p_N,
                                                      const torchfea_handle_tensor *p_kappa, int32_t p_abaqus_volume,
                                                      torchfea_handle_material_definition **p_out_material)
{
    return output(
        p_out_material,
        [&]
        {
            return new torchfea_handle_material_definition{std::make_shared<torchfea::ArrudaBoyceDefinition>(
                torchfea::ArrudaBoyceParameters(tensor(p_mu), tensor(p_N), tensor(p_kappa)), p_abaqus_volume != 0)};
        });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_abaqus_volume(
    const torchfea_handle_material_definition *p_definition, int32_t *p_out_enabled)
{
    return output(p_out_enabled,
                  [&] { return read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_abaqus_volume; });
}

torchfea_status torchfea_create_OgdenDefinition(const torchfea_handle_tensor *p_mu,
                                                const torchfea_handle_tensor *p_alpha,
                                                const torchfea_handle_tensor *p_kappa,
                                                torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::OgdenDefinition>(
                          torchfea::OgdenParameters(tensor(p_mu), tensor(p_alpha), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_function_MaterialDefinition_get_type(const torchfea_handle_material_definition *p_definition,
                                                              const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

torchfea_status torchfea_function_LinearElasticDefinition_get_young(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::LinearElasticDefinition>(p_definition).m_parameters.m_E.clone()); });
}

torchfea_status torchfea_function_LinearElasticDefinition_get_poisson(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::LinearElasticDefinition>(p_definition).m_parameters.m_nu.clone()); });
}

torchfea_status torchfea_function_NeoHookeanDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                              torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::NeoHookeanDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_NeoHookeanDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::NeoHookeanDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_NeoHookeanLnJDefinition_get_mu(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::NeoHookeanLnJDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_NeoHookeanLnJDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value, [&]
        { return owned(read_record<torchfea::NeoHookeanLnJDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_MooneyRivlinDefinition_get_c10(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::MooneyRivlinDefinition>(p_definition).m_parameters.m_c10.clone()); });
}

torchfea_status torchfea_function_MooneyRivlinDefinition_get_c01(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::MooneyRivlinDefinition>(p_definition).m_parameters.m_c01.clone()); });
}

torchfea_status torchfea_function_MooneyRivlinDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value, [&]
        { return owned(read_record<torchfea::MooneyRivlinDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_c1(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_c1.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_c2(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_c2.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_c3(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_c3.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_kappa(const torchfea_handle_material_definition *p_definition,
                                                           torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_GentDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::GentDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_GentDefinition_get_jm(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::GentDefinition>(p_definition).m_parameters.m_Jm.clone()); });
}

torchfea_status torchfea_function_GentDefinition_get_kappa(const torchfea_handle_material_definition *p_definition,
                                                           torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::GentDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                               torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_n(const torchfea_handle_material_definition *p_definition,
                                                              torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_parameters.m_N.clone()); });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_OgdenDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                         torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::OgdenDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_OgdenDefinition_get_alpha(const torchfea_handle_material_definition *p_definition,
                                                            torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::OgdenDefinition>(p_definition).m_parameters.m_alpha.clone()); });
}

torchfea_status torchfea_function_OgdenDefinition_get_kappa(const torchfea_handle_material_definition *p_definition,
                                                            torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::OgdenDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

void torchfea_destroy_MaterialDefinition(torchfea_handle_material_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_C3D4Definition(const int64_t *p_connectivity, const size_t p_size,
                                               const torchfea_handle_material_definition *p_material,
                                               torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D4Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D6Definition(const int64_t *p_connectivity, const size_t p_size,
                                               const torchfea_handle_material_definition *p_material,
                                               torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D6Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D8Definition(const int64_t *p_connectivity, const size_t p_size,
                                               const torchfea_handle_material_definition *p_material,
                                               torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D8Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D10Definition(const int64_t *p_connectivity, const size_t p_size,
                                                const torchfea_handle_material_definition *p_material,
                                                torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D10Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D15Definition(const int64_t *p_connectivity, const size_t p_size,
                                                const torchfea_handle_material_definition *p_material,
                                                torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D15Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D20Definition(const int64_t *p_connectivity, const size_t p_size,
                                                const torchfea_handle_material_definition *p_material,
                                                torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D20Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_function_ElementDefinition_get_connectivity(
    const torchfea_handle_element_definition *p_element, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &rows = required(p_element).m_value->m_elems;
                      const auto width = rows.empty() ? 0 : rows.front().size();
                      auto result =
                          torch::empty({static_cast<int64_t>(rows.size()), static_cast<int64_t>(width)}, torch::kLong);
                      auto *values = result.data_ptr<int64_t>();
                      for (const auto &row : rows)
                      {
                          require(row.size() == width, "Inconsistent connectivity row sizes.");
                          values = std::copy(row.begin(), row.end(), values);
                      }
                      return owned(std::move(result));
                  });
}

torchfea_status torchfea_function_ElementDefinition_get_material(const torchfea_handle_element_definition *p_element,
                                                                 const char *p_name,
                                                                 torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          required(p_element).m_value->get_materials().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_ElementDefinition_get_type(const torchfea_handle_element_definition *p_definition,
                                                             const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

void torchfea_destroy_ElementDefinition(torchfea_handle_element_definition *p_handle)
{
    delete p_handle;
}

// Part definitions

torchfea_status torchfea_create_PartDefinition(const torchfea_handle_tensor *p_nodes, const uint8_t p_order,
                                               torchfea_handle_part_definition **p_out_part)
{
    return output(p_out_part,
                  [&]
                  {
                      const auto &nodes = tensor(p_nodes);
                      require(nodes.dim() == 2 && nodes.size(1) == 3 && nodes.is_floating_point(),
                              "Expected nodes [n,3].");
                      return new torchfea_handle_part_definition{
                          torchfea::PartDefinition(torchfea::PartParameters(nodes), p_order)};
                  });
}

torchfea_status torchfea_function_PartDefinition_set_parameters(torchfea_handle_part_definition *p_part,
                                                                const torchfea_handle_tensor *p_nodes)
{
    return invoke_api(
        [&]
        {
            auto &parameters = required(p_part).m_value.m_parameters;
            const auto &nodes = tensor(p_nodes);
            require(nodes.sizes() == parameters.m_nodes.sizes() && nodes.is_floating_point(),
                    "Expected the source node shape.");
            parameters = torchfea::PartParameters(nodes);
        });
}

torchfea_status torchfea_function_PartDefinition_get_nodes(const torchfea_handle_part_definition *p_part,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_part).m_value.m_parameters.m_nodes.clone()); });
}

torchfea_status torchfea_function_PartDefinition_set_order(torchfea_handle_part_definition *p_part,
                                                           const uint8_t p_order)
{
    return invoke_api([&] { required(p_part).m_value.m_order = p_order; });
}

torchfea_status torchfea_function_PartDefinition_get_order(const torchfea_handle_part_definition *p_part,
                                                           uint8_t *p_out_order)
{
    return output(p_out_order, [&] { return required(p_part).m_value.m_order; });
}

torchfea_status torchfea_function_PartDefinition_set_element(torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             const torchfea_handle_element_definition *p_element)
{
    return invoke_api(
        [&]
        {
            const auto &block = required(p_element).m_value;
            auto &part = required(p_part).m_value;
            const auto count = part.m_parameters.m_nodes.size(0);
            for (const auto &row : block->m_elems)
            {
                for (const auto node : row)
                {
                    require(node >= 0 && node < count, "Node index outside the source mesh.");
                }
            }
            part.set_element(block, name(p_name));
        });
}

torchfea_status torchfea_function_PartDefinition_set_node_set(torchfea_handle_part_definition *p_part,
                                                              const char *p_name, const int64_t *p_members,
                                                              const size_t p_count)
{
    return invoke_api(
        [&]
        {
            auto &part = required(p_part).m_value;
            auto members = indices(p_members, p_count);
            for (const auto node : members)
            {
                require(node >= 0 && node < part.m_parameters.m_nodes.size(0), "Node outside the source mesh.");
            }
            part.set_node_set(std::move(members), name(p_name));
        });
}

torchfea_status torchfea_function_PartDefinition_get_node_set(const torchfea_handle_part_definition *p_part,
                                                              const char *p_name, torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor,
        [&] { return owned(torch::tensor(required(p_part).m_value.get_node_sets().at(name(p_name)), torch::kLong)); });
}

torchfea_status torchfea_function_PartDefinition_get_element_count(const torchfea_handle_part_definition *p_part,
                                                                   size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_part).m_value.get_elements().size(); });
}

torchfea_status torchfea_function_PartDefinition_get_element_name(const torchfea_handle_part_definition *p_part,
                                                                  const size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_part).m_value.get_elements(), p_index); });
}

torchfea_status torchfea_function_PartDefinition_get_node_set_count(const torchfea_handle_part_definition *p_part,
                                                                    size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_part).m_value.get_node_sets().size(); });
}

torchfea_status torchfea_function_PartDefinition_get_node_set_name(const torchfea_handle_part_definition *p_part,
                                                                   const size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_part).m_value.get_node_sets(), p_index); });
}

torchfea_status torchfea_function_PartDefinition_get_surface_count(const torchfea_handle_part_definition *p_part,
                                                                   size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_part).m_value.get_surfaces().size(); });
}

torchfea_status torchfea_function_PartDefinition_get_surface_name(const torchfea_handle_part_definition *p_part,
                                                                  const size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_part).m_value.get_surfaces(), p_index); });
}

torchfea_status torchfea_function_PartDefinition_get_element(const torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             torchfea_handle_element_definition **p_out_element)
{
    return output(
        p_out_element, [&]
        { return new torchfea_handle_element_definition{required(p_part).m_value.get_elements().at(name(p_name))}; });
}

torchfea_status torchfea_function_ElementDefinition_add_material(torchfea_handle_element_definition *p_element,
                                                                 const torchfea_handle_material_definition *p_material,
                                                                 const char *p_name, int32_t p_restricted,
                                                                 const int64_t *p_rows, size_t p_count)
{
    return invoke_api(
        [&]
        {
            require(p_restricted || !p_count, "Unexpected rows for a full-block material.");
            editable_block(p_element).add_material(required(p_material).m_value, name(p_name),
                                                   p_restricted ? std::optional{indices(p_rows, p_count)}
                                                                : std::nullopt);
        });
}

torchfea_status torchfea_function_ElementDefinition_get_material_count(
    const torchfea_handle_element_definition *p_element, size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_element).m_value->get_materials().size(); });
}

torchfea_status torchfea_function_ElementDefinition_get_material_name(
    const torchfea_handle_element_definition *p_element, size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_element).m_value->get_materials(), p_index); });
}

torchfea_status torchfea_function_ElementDefinition_get_material_indices(
    const torchfea_handle_element_definition *p_element, const char *p_name, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &block = *required(p_element).m_value;
                      block.get_materials().at(name(p_name));
                      const auto it = block.get_material_element_indices().find(p_name);
                      return it == block.get_material_element_indices().end()
                                 ? nullptr
                                 : owned(torch::tensor(it->second, torch::kLong));
                  });
}

torchfea_status torchfea_create_SurfaceDefinition(torchfea_handle_surface_definition **p_out_surface)
{
    return output(p_out_surface, [&] { return new torchfea_handle_surface_definition{torchfea::SurfaceDefinition()}; });
}

torchfea_status torchfea_function_SurfaceDefinition_add_group(torchfea_handle_surface_definition *p_surface,
                                                              const char *p_block, const int64_t *p_rows,
                                                              size_t p_count, int64_t p_face)
{
    return invoke_api(
        [&]
        {
            require(p_face >= 0 && p_count, "Expected a nonempty group and a valid face number.");
            required(p_surface).m_value.m_groups.push_back({name(p_block), indices(p_rows, p_count), p_face});
        });
}

torchfea_status torchfea_function_SurfaceDefinition_get_group_count(const torchfea_handle_surface_definition *p_surface,
                                                                    size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_surface).m_value.m_groups.size(); });
}

torchfea_status torchfea_function_SurfaceDefinition_get_element_name(
    const torchfea_handle_surface_definition *p_surface, size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return required(p_surface).m_value.m_groups.at(p_index).m_element_name.c_str(); });
}

torchfea_status torchfea_function_SurfaceDefinition_get_indices(const torchfea_handle_surface_definition *p_surface,
                                                                size_t p_index, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      return owned(torch::tensor(required(p_surface).m_value.m_groups.at(p_index).m_element_indices,
                                                 torch::kLong));
                  });
}

torchfea_status torchfea_function_SurfaceDefinition_get_face(const torchfea_handle_surface_definition *p_surface,
                                                             size_t p_index, int64_t *p_out_face)
{
    return output(p_out_face, [&] { return required(p_surface).m_value.m_groups.at(p_index).m_face; });
}

torchfea_status torchfea_function_PartDefinition_set_surface(torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             const torchfea_handle_surface_definition *p_surface)
{
    return invoke_api(
        [&]
        {
            required(p_part).m_value.set_surface(
                std::make_shared<torchfea::SurfaceDefinition>(required(p_surface).m_value), name(p_name));
        });
}

torchfea_status torchfea_function_PartDefinition_get_surface(const torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             torchfea_handle_surface_definition **p_out_surface)
{
    return output(
        p_out_surface, [&]
        { return new torchfea_handle_surface_definition{*required(p_part).m_value.get_surfaces().at(name(p_name))}; });
}

torchfea_status torchfea_function_Part_get_surface(torchfea_handle_part *p_part, const char *p_name,
                                                   torchfea_handle_surface **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<torchfea::Part>(p_part).get_surface(name(p_name)); });
}

torchfea_status torchfea_function_Part_get_const_surface(const torchfea_handle_part *p_part, const char *p_name,
                                                         const torchfea_handle_surface **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<const torchfea::Part>(p_part).get_surface(name(p_name)); });
}

torchfea_status torchfea_function_Surface_get_definition(const torchfea_handle_surface *p_surface,
                                                         torchfea_handle_surface_definition **p_out_surface)
{
    return output(p_out_surface,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Surface>(p_surface);
                      return new torchfea_handle_surface_definition{value.get_definition()};
                  });
}

torchfea_status torchfea_function_Surface_get_triangle_mesh(const torchfea_handle_surface *p_surface,
                                                            torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Surface>(p_surface);
                      return owned(value.get_triangle_mesh());
                  });
}

torchfea_status torchfea_function_Surface_get_group_count(const torchfea_handle_surface *p_component,
                                                          size_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Surface>(p_component).get_num_faces(); });
}

torchfea_status torchfea_function_Surface_get_connectivity(const torchfea_handle_surface *p_component, size_t p_index,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor,
        [&] { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_connectivity.clone()); });
}

torchfea_status torchfea_function_Surface_get_normals(const torchfea_handle_surface *p_component, size_t p_index,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_normals.clone()); });
}

torchfea_status torchfea_function_Surface_get_points(const torchfea_handle_surface *p_component, size_t p_index,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_points.clone()); });
}

torchfea_status torchfea_function_Surface_get_weights(const torchfea_handle_surface *p_component, size_t p_index,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_weights.clone()); });
}

torchfea_status torchfea_function_Surface_get_jacobian(const torchfea_handle_surface *p_component, size_t p_index,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_jacobian.clone()); });
}

torchfea_status torchfea_function_Surface_get_det_jacobian(const torchfea_handle_surface *p_component, size_t p_index,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor,
        [&] { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_det_jacobian.clone()); });
}

void torchfea_destroy_SurfaceDefinition(torchfea_handle_surface_definition *p_handle)
{
    delete p_handle;
}

void torchfea_destroy_PartDefinition(torchfea_handle_part_definition *p_handle)
{
    delete p_handle;
}

// Placement, boundary and constraint definitions

torchfea_status torchfea_create_InstanceDefinition(const char *p_part_name, const torchfea_handle_tensor *p_translation,
                                                   const torchfea_handle_tensor *p_rotation,
                                                   torchfea_handle_instance_definition **p_out_instance)
{
    return output(
        p_out_instance,
        [&]
        {
            return new torchfea_handle_instance_definition{std::make_shared<torchfea::InstanceDefinition>(
                name(p_part_name), torchfea::InstanceParameters(p_translation ? tensor(p_translation) : torch::Tensor{},
                                                                p_rotation ? tensor(p_rotation) : torch::Tensor{}))};
        });
}

torchfea_status torchfea_function_InstanceDefinition_get_part_name(
    const torchfea_handle_instance_definition *p_instance, const char **p_out_name)
{
    return output(p_out_name, [&] { return required(p_instance).m_value->m_part_name.c_str(); });
}

torchfea_status torchfea_function_InstanceDefinition_get_translation(
    const torchfea_handle_instance_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::InstanceDefinition>(p_definition);
                      return !value.m_parameters.m_translation.defined()
                                 ? nullptr
                                 : owned(value.m_parameters.m_translation.clone());
                  });
}

torchfea_status torchfea_function_InstanceDefinition_get_rotation(
    const torchfea_handle_instance_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::InstanceDefinition>(p_definition);
                      return !value.m_parameters.m_rotation.defined() ? nullptr
                                                                      : owned(value.m_parameters.m_rotation.clone());
                  });
}

void torchfea_destroy_InstanceDefinition(torchfea_handle_instance_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_ReferencePointDefinition(const torchfea_handle_tensor *p_node,
                                                         torchfea_handle_reference_point_definition **p_out_point)
{
    return output(p_out_point,
                  [&]
                  {
                      return new torchfea_handle_reference_point_definition{
                          std::make_shared<torchfea::ReferencePointDefinition>(
                              torchfea::ReferencePointParameters(tensor(p_node)))};
                  });
}

torchfea_status torchfea_function_ReferencePointDefinition_get_node(
    const torchfea_handle_reference_point_definition *p_point, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_point).m_value->m_parameters.m_node.clone()); });
}

void torchfea_destroy_ReferencePointDefinition(torchfea_handle_reference_point_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_BoundaryConditionDefinition(const char *p_instance_name, const char *p_node_set_name,
                                                            const int64_t *p_components, const size_t p_count,
                                                            torchfea_handle_boundary_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_boundary_definition{
                          std::make_shared<torchfea::BoundaryConditionDefinition>(
                              name(p_instance_name), name(p_node_set_name), indices(p_components, p_count))};
                  });
}

torchfea_status torchfea_create_BoundaryConditionRpDefinition(const char *p_rp_name, const int64_t *p_components,
                                                              const size_t p_count,
                                                              torchfea_handle_boundary_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_boundary_definition{
                          std::make_shared<torchfea::BoundaryConditionRpDefinition>(name(p_rp_name),
                                                                                    indices(p_components, p_count))};
                  });
}

torchfea_status torchfea_function_BoundaryDefinition_get_type(const torchfea_handle_boundary_definition *p_definition,
                                                              const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

torchfea_status torchfea_function_BoundaryConditionDefinition_get_instance_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value, [&]
                  { return read_record<torchfea::BoundaryConditionDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_BoundaryConditionDefinition_get_node_set_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value, [&]
                  { return read_record<torchfea::BoundaryConditionDefinition>(p_definition).m_node_set_name.c_str(); });
}

torchfea_status torchfea_function_BoundaryConditionDefinition_get_components(
    const torchfea_handle_boundary_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::BoundaryConditionDefinition>(p_definition);
                      return owned(torch::tensor(value.m_components, torch::kLong));
                  });
}

torchfea_status torchfea_function_BoundaryConditionRpDefinition_get_rp_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::BoundaryConditionRpDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_BoundaryConditionRpDefinition_get_components(
    const torchfea_handle_boundary_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::BoundaryConditionRpDefinition>(p_definition);
                      return owned(torch::tensor(value.m_components, torch::kLong));
                  });
}

void torchfea_destroy_BoundaryDefinition(torchfea_handle_boundary_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_CoupleDefinition(const char *p_instance_name, const char *p_node_set_name,
                                                 const char *p_rp_name,
                                                 torchfea_handle_constraint_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_constraint_definition{std::make_shared<torchfea::CoupleDefinition>(
                          name(p_instance_name), name(p_node_set_name), name(p_rp_name))};
                  });
}

torchfea_status torchfea_function_CoupleDefinition_get_instance_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::CoupleDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_CoupleDefinition_get_node_set_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::CoupleDefinition>(p_definition).m_node_set_name.c_str(); });
}

torchfea_status torchfea_function_CoupleDefinition_get_rp_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::CoupleDefinition>(p_definition).m_rp_name.c_str(); });
}

void torchfea_destroy_ConstraintDefinition(torchfea_handle_constraint_definition *p_handle)
{
    delete p_handle;
}

// Load definitions

torchfea_status torchfea_create_PressureDefinition(const char *p_instance_name, const char *p_surface_name,
                                                   torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::PressureDefinition>(name(p_instance_name), name(p_surface_name))};
                  });
}

torchfea_status torchfea_create_ConcentrateForceDefinition(const char *p_rp_name,
                                                           torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::ConcentrateForceDefinition>(name(p_rp_name))};
                  });
}

torchfea_status torchfea_create_MomentDefinition(const char *p_rp_name,
                                                 torchfea_handle_load_definition **p_out_definition)
{
    return output(
        p_out_definition, [&]
        { return new torchfea_handle_load_definition{std::make_shared<torchfea::MomentDefinition>(name(p_rp_name))}; });
}

torchfea_status torchfea_create_BodyForceDefinition(const char *p_instance_name, const char *p_element_name,
                                                    torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::BodyForceDefinition>(name(p_instance_name), name(p_element_name))};
                  });
}

torchfea_status torchfea_create_PenaltyDofDefinition(const char *p_obj_name, const int64_t p_local_dof,
                                                     const char *p_obj_type,
                                                     torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{std::make_shared<torchfea::PenaltyDofDefinition>(
                          name(p_obj_name), p_local_dof, p_obj_type ? name(p_obj_type) : "auto")};
                  });
}

torchfea_status torchfea_create_SpringRpRpDefinition(const char *p_rp_name1, const char *p_rp_name2,
                                                     torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SpringRpRpDefinition>(name(p_rp_name1), name(p_rp_name2))};
                  });
}

torchfea_status torchfea_create_SpringRpPointDefinition(const char *p_rp_name,
                                                        torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SpringRpPointDefinition>(name(p_rp_name))};
                  });
}

torchfea_status torchfea_create_SphericalJointDefinition(const char *p_rp_name1, const char *p_rp_name2,
                                                         torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SphericalJointDefinition>(name(p_rp_name1), name(p_rp_name2))};
                  });
}

torchfea_status torchfea_create_SingleDoFJointDefinition(const char *p_rp_name1, const char *p_rp_name2,
                                                         torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          std::make_shared<torchfea::SingleDoFJointDefinition>(name(p_rp_name1), name(p_rp_name2))};
                  });
}

torchfea_status torchfea_create_ContactDefinition(const char *p_instance_name1, const char *p_instance_name2,
                                                  const char *p_surface_name1, const char *p_surface_name2,
                                                  const double p_mesh_size, const int64_t p_pair_batch_size,
                                                  torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{std::make_shared<torchfea::ContactDefinition>(
                          name(p_instance_name1), name(p_instance_name2), name(p_surface_name1), name(p_surface_name2),
                          p_mesh_size, p_pair_batch_size)};
                  });
}

torchfea_status torchfea_create_ContactSelfDefinition(const char *p_instance_name, const char *p_surface_name,
                                                      const double p_ignore_min_normal,
                                                      const double p_ignore_max_normal,
                                                      const double p_initial_detect_ratio, const double p_mesh_size,
                                                      const int64_t p_pair_batch_size,
                                                      torchfea_handle_load_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_load_definition{std::make_shared<torchfea::ContactSelfDefinition>(
                          name(p_instance_name), name(p_surface_name), p_ignore_min_normal, p_ignore_max_normal,
                          p_initial_detect_ratio, p_mesh_size, p_pair_batch_size)};
                  });
}

torchfea_status torchfea_function_LoadDefinition_get_type(const torchfea_handle_load_definition *p_definition,
                                                          const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

torchfea_status torchfea_function_PressureDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PressureDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_PressureDefinition_get_surface_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PressureDefinition>(p_definition).m_surface_name.c_str(); });
}

torchfea_status torchfea_function_ConcentrateForceDefinition_get_rp_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ConcentrateForceDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_MomentDefinition_get_rp_name(const torchfea_handle_load_definition *p_definition,
                                                               const char **p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::MomentDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_BodyForceDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::BodyForceDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_BodyForceDefinition_get_element_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::BodyForceDefinition>(p_definition).m_element_name.c_str(); });
}

torchfea_status torchfea_function_PenaltyDofDefinition_get_obj_name(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PenaltyDofDefinition>(p_definition).m_obj_name.c_str(); });
}

torchfea_status torchfea_function_PenaltyDofDefinition_get_local_dof(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::PenaltyDofDefinition>(p_definition).m_local_dof; });
}

torchfea_status torchfea_function_PenaltyDofDefinition_get_obj_type(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::PenaltyDofDefinition>(p_definition).m_obj_type.c_str(); });
}

torchfea_status torchfea_function_SpringRpRpDefinition_get_rp_name1(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SpringRpRpDefinition>(p_definition).m_rp_name1.c_str(); });
}

torchfea_status torchfea_function_SpringRpRpDefinition_get_rp_name2(const torchfea_handle_load_definition *p_definition,
                                                                    const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SpringRpRpDefinition>(p_definition).m_rp_name2.c_str(); });
}

torchfea_status torchfea_function_SpringRpPointDefinition_get_rp_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SpringRpPointDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_SphericalJointDefinition_get_rp_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SphericalJointDefinition>(p_definition).m_rp_name1.c_str(); });
}

torchfea_status torchfea_function_SphericalJointDefinition_get_rp_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SphericalJointDefinition>(p_definition).m_rp_name2.c_str(); });
}

torchfea_status torchfea_function_SingleDoFJointDefinition_get_rp_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SingleDoFJointDefinition>(p_definition).m_rp_name1.c_str(); });
}

torchfea_status torchfea_function_SingleDoFJointDefinition_get_rp_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::SingleDoFJointDefinition>(p_definition).m_rp_name2.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_instance_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_instance_name1.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_instance_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_instance_name2.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_surface_name1(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_surface_name1.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_surface_name2(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_surface_name2.c_str(); });
}

torchfea_status torchfea_function_ContactDefinition_get_mesh_size(const torchfea_handle_load_definition *p_definition,
                                                                  double *p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_mesh_size; });
}

torchfea_status torchfea_function_ContactDefinition_get_pair_batch_size(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactDefinition>(p_definition).m_pair_batch_size; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_instance_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_surface_name(
    const torchfea_handle_load_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_surface_name.c_str(); });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_ignore_min_normal(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_ignore_min_normal; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_ignore_max_normal(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_ignore_max_normal; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_initial_detect_ratio(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_initial_detect_ratio; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_mesh_size(
    const torchfea_handle_load_definition *p_definition, double *p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_mesh_size; });
}

torchfea_status torchfea_function_ContactSelfDefinition_get_pair_batch_size(
    const torchfea_handle_load_definition *p_definition, int64_t *p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::ContactSelfDefinition>(p_definition).m_pair_batch_size; });
}

void torchfea_destroy_LoadDefinition(torchfea_handle_load_definition *p_handle)
{
    delete p_handle;
}

// Assembly definitions

torchfea_status torchfea_create_AssemblyDefinition(torchfea_handle_assembly_definition **p_out_definition)
{
    return output(
        p_out_definition,
        [&] { return reinterpret_cast<torchfea_handle_assembly_definition *>(new torchfea::AssemblyDefinition()); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_load_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_loads().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_load_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      const auto &loads = borrow<const torchfea::AssemblyDefinition>(p_definition).get_loads();
                      return entry_name(loads, p_index);
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_assign(torchfea_handle_assembly_definition *p_definition,
                                                            const torchfea_handle_assembly_definition *p_source)
{
    return invoke_api(
        [&]
        { borrow<torchfea::AssemblyDefinition>(p_definition) = borrow<const torchfea::AssemblyDefinition>(p_source); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_part_parameters(
    torchfea_handle_assembly_definition *p_definition, const char *p_name, const torchfea_handle_tensor *p_nodes)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition)
                .set_part_parameters(name(p_name), torchfea::PartParameters(required(p_nodes).m_value));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_model_hash(
    const torchfea_handle_assembly_definition *p_definition, const char **p_out_hash)
{
    return output(p_out_hash,
                  [&]
                  {
                      thread_local std::string hash;
                      hash = borrow<const torchfea::AssemblyDefinition>(p_definition).get_model_hash();
                      return hash.c_str();
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_clone(const torchfea_handle_assembly_definition *p_definition,
                                                           torchfea_handle_assembly_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return reinterpret_cast<torchfea_handle_assembly_definition *>(
                          new torchfea::AssemblyDefinition(borrow<const torchfea::AssemblyDefinition>(p_definition)));
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_part_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_parts().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_part_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name,
        [&] { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_parts(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_part(torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              const torchfea_handle_part_definition *p_child)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition)
                .set_part(std::make_shared<torchfea::PartDefinition>(required(p_child).m_value), name(p_name));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_part(const torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              torchfea_handle_part_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_part_definition{
                          *borrow<const torchfea::AssemblyDefinition>(p_definition).get_parts().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_instance_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_instances().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_instance_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name,
        [&] { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_instances(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_instance(torchfea_handle_assembly_definition *p_definition,
                                                                  const char *p_name,
                                                                  const torchfea_handle_instance_definition *p_child)
{
    return invoke_api(
        [&]
        { borrow<torchfea::AssemblyDefinition>(p_definition).set_instance(required(p_child).m_value, name(p_name)); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_instance(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_instance_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_instance_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_instances().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_reference_point_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count, [&]
                  { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_reference_points().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_reference_point_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_reference_points(),
                                        p_index);
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_set_reference_point(
    torchfea_handle_assembly_definition *p_definition, const char *p_name,
    const torchfea_handle_reference_point_definition *p_child)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition)
                .set_reference_point(required(p_child).m_value, name(p_name));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_reference_point(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_reference_point_definition **p_out_child)
{
    return output(
        p_out_child,
        [&]
        {
            return new torchfea_handle_reference_point_definition{
                borrow<const torchfea::AssemblyDefinition>(p_definition).get_reference_points().at(name(p_name))};
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_constraint_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_constraints().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_constraint_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name, [&]
        { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_constraints(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_constraint(
    torchfea_handle_assembly_definition *p_definition, const char *p_name,
    const torchfea_handle_constraint_definition *p_child)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition).set_constraint(required(p_child).m_value, name(p_name));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_constraint(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_constraint_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_constraint_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_constraints().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_boundary_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_boundaries().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_boundary_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name,
        [&] { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_boundaries(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_boundary(torchfea_handle_assembly_definition *p_definition,
                                                                  const char *p_name,
                                                                  const torchfea_handle_boundary_definition *p_child)
{
    return invoke_api(
        [&]
        { borrow<torchfea::AssemblyDefinition>(p_definition).set_boundary(required(p_child).m_value, name(p_name)); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_boundary(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_boundary_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_boundary_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_boundaries().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_set_load(torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              const torchfea_handle_load_definition *p_child)
{
    return invoke_api(
        [&] { borrow<torchfea::AssemblyDefinition>(p_definition).set_load(required(p_child).m_value, name(p_name)); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_load(const torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              torchfea_handle_load_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_loads().at(name(p_name))};
                  });
}

void torchfea_destroy_AssemblyDefinition(torchfea_handle_assembly_definition *p_handle)
{
    delete reinterpret_cast<torchfea::AssemblyDefinition *>(p_handle);
}

// Controller and static options

torchfea_status torchfea_function_StaticOptions_get_defaults(torchfea_static_options *p_out_options)
{
    return output(p_out_options,
                  [&]
                  {
                      const torchfea::StaticOptions value;
                      return static_options(value, nullptr, 0);
                  });
}

torchfea_status torchfea_create_FEAController(const torchfea_handle_assembly_definition *p_definition,
                                              const torchfea_static_options *p_options,
                                              torchfea_handle_fea_controller **p_out_controller)
{
    return output(p_out_controller,
                  [&]
                  {
                      return new torchfea_handle_fea_controller{std::make_shared<torchfea::FEAController>(
                          borrow<const torchfea::AssemblyDefinition>(p_definition), options(p_options))};
                  });
}

torchfea_status torchfea_function_Compat_load_legacy_model(const char *p_path, const char *const *p_devices,
                                                           const size_t p_count,
                                                           torchfea_handle_fea_controller **p_out_controller)
{
    return output(p_out_controller,
                  [&]() -> torchfea_handle_fea_controller *
                  {
#ifdef TORCHFEA_ENABLE_COMPAT
                      return new torchfea_handle_fea_controller{
                          torchfea::compat::load_legacy_model(path(p_path), devices(p_devices, p_count))};
#else
            throw std::runtime_error("Legacy model import requires TORCHFEA_ENABLE_COMPAT=ON.");
#endif
                  });
}

torchfea_status torchfea_function_FEAController_load_model(const char *p_path, const char *const *p_devices,
                                                           const size_t p_count,
                                                           torchfea_handle_fea_controller **p_out_controller)
{
    const auto status = output(p_out_controller,
                               [&]() -> torchfea_handle_fea_controller *
                               {
                                   auto model =
                                       torchfea::FEAController::load_model(path(p_path), devices(p_devices, p_count));
                                   return model ? new torchfea_handle_fea_controller{std::move(model)} : nullptr;
                               });
    return status == TORCHFEA_OK && !*p_out_controller ? fail(TORCHFEA_IO_ERROR, "Unknown model or load type.")
                                                       : status;
}

torchfea_status torchfea_function_FEAController_save_model(const torchfea_handle_fea_controller *p_controller,
                                                           const char *p_path)
{
    return invoke_api([&] { required(p_controller).m_value->save_model(path(p_path)); });
}

torchfea_status torchfea_function_FEAController_set_solver(torchfea_handle_fea_controller *p_controller,
                                                           const torchfea_static_options *p_options)
{
    return invoke_api(
        [&]
        {
            required(p_controller)
                .m_value->set_solver(std::make_unique<torchfea::StaticImplicitSolver>(options(p_options)));
        });
}

torchfea_status torchfea_function_FEAController_get_definition(
    const torchfea_handle_fea_controller *p_controller, const torchfea_handle_assembly_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return reinterpret_cast<const torchfea_handle_assembly_definition *>(
                          &required(p_controller).m_value->get_definition());
                  });
}

torchfea_status torchfea_function_FEAController_get_solver(torchfea_handle_fea_controller *p_controller,
                                                           torchfea_handle_static_implicit_solver **p_out_solver)
{
    return output(p_out_solver, [&] { return &required(p_controller).m_solver; });
}

torchfea_status torchfea_function_FEAController_get_assembly(torchfea_handle_fea_controller *p_controller,
                                                             torchfea_handle_assembly **p_out_assembly)
{
    return output(
        p_out_assembly,
        [&] { return reinterpret_cast<torchfea_handle_assembly *>(&required(p_controller).m_value->get_assembly()); });
}

torchfea_status torchfea_function_FEAController_initialize(torchfea_handle_fea_controller *p_controller)
{
    return invoke_api([&] { required(p_controller).m_value->initialize(); });
}

torchfea_status torchfea_function_FEAController_solve(torchfea_handle_fea_controller *p_controller,
                                                      const torchfea_handle_tensor *p_gc0)
{
    return invoke_api(
        [&]
        {
            auto &controller = *required(p_controller).m_value;
            controller.solve(initial_gc(controller.get_solver(), p_gc0));
        });
}

torchfea_status torchfea_function_FEAController_solve_with_initial_gc(torchfea_handle_fea_controller *p_controller,
                                                                      const char *const *p_names,
                                                                      const torchfea_handle_tensor *const *p_values,
                                                                      const size_t p_count)
{
    return invoke_api([&] { required(p_controller).m_value->solve(initial_gc(p_names, p_values, p_count)); });
}

torchfea_status torchfea_function_FEAController_has_assembly(const torchfea_handle_fea_controller *p_controller,
                                                             int32_t *p_out_built)
{
    return output(p_out_built, [&] { return required(p_controller).m_value->has_assembly(); });
}

void torchfea_destroy_FEAController(torchfea_handle_fea_controller *p_handle)
{
    delete p_handle;
}

// Work conditions and load parameters

torchfea_status torchfea_create_WorkCondition(const char *p_name, torchfea_handle_work_condition **p_out_step)
{
    return output(p_out_step, [&] { return new torchfea_handle_work_condition{{name(p_name), {}}}; });
}

torchfea_status torchfea_function_WorkCondition_set_load_parameters(torchfea_handle_work_condition *p_step,
                                                                    const char *p_name,
                                                                    const torchfea_handle_load_parameters *p_parameters)
{
    return invoke_api(
        [&]
        { required(p_step).m_value.m_load_parameters.insert_or_assign(name(p_name), required(p_parameters).m_value); });
}

torchfea_status torchfea_function_WorkCondition_get_load_parameters(const torchfea_handle_work_condition *p_step,
                                                                    const char *p_name,
                                                                    torchfea_handle_load_parameters **p_out_parameters)
{
    return output(
        p_out_parameters, [&]
        { return new torchfea_handle_load_parameters{required(p_step).m_value.m_load_parameters.at(name(p_name))}; });
}

torchfea_status torchfea_function_WorkCondition_get_name(const torchfea_handle_work_condition *p_step,
                                                         const char **p_out_value)
{
    return output(p_out_value, [&] { return required(p_step).m_value.m_name.c_str(); });
}

torchfea_status torchfea_function_WorkCondition_get_load_count(const torchfea_handle_work_condition *p_step,
                                                               size_t *p_out_value)
{
    return output(p_out_value, [&] { return required(p_step).m_value.m_load_parameters.size(); });
}

torchfea_status torchfea_function_WorkCondition_get_load_name(const torchfea_handle_work_condition *p_step,
                                                              const size_t p_index, const char **p_out_value)
{
    return output(p_out_value, [&] { return entry_name(required(p_step).m_value.m_load_parameters, p_index); });
}

void torchfea_destroy_WorkCondition(torchfea_handle_work_condition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_PressureParameters(const torchfea_handle_tensor *p_pressure,
                                                   torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::PressureParameters>(tensor(p_pressure))};
                  });
}

torchfea_status torchfea_create_ConcentrateForceParameters(const torchfea_handle_tensor *p_force,
                                                           torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::ConcentrateForceParameters>(tensor(p_force))};
                  });
}

torchfea_status torchfea_create_MomentParameters(const torchfea_handle_tensor *p_moment,
                                                 torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::MomentParameters>(tensor(p_moment))};
                  });
}

torchfea_status torchfea_create_BodyForceParameters(const torchfea_handle_tensor *p_force_density,
                                                    torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::BodyForceParameters>(tensor(p_force_density))};
                  });
}

torchfea_status torchfea_create_PenaltyDofParameters(const torchfea_handle_tensor *p_k,
                                                     const torchfea_handle_tensor *p_target,
                                                     torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{
                          std::make_shared<torchfea::PenaltyDofParameters>(tensor(p_k), tensor(p_target))};
                  });
}

torchfea_status torchfea_create_SpringRpRpParameters(const torchfea_handle_tensor *p_k,
                                                     const torchfea_handle_tensor *p_rest_length,
                                                     torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SpringRpRpParameters>(
                          tensor(p_k), p_rest_length ? tensor(p_rest_length) : torch::Tensor{})};
                  });
}

torchfea_status torchfea_create_SpringRpPointParameters(const torchfea_handle_tensor *p_k,
                                                        const torchfea_handle_tensor *p_point,
                                                        const torchfea_handle_tensor *p_rest_length,
                                                        torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SpringRpPointParameters>(
                          tensor(p_k), tensor(p_point), p_rest_length ? tensor(p_rest_length) : torch::Tensor{})};
                  });
}

torchfea_status torchfea_create_SphericalJointParameters(const torchfea_handle_tensor *p_k,
                                                         const torchfea_handle_tensor *p_connection_point,
                                                         torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SphericalJointParameters>(
                          tensor(p_k), tensor(p_connection_point))};
                  });
}

torchfea_status torchfea_create_SingleDoFJointParameters(const torchfea_handle_tensor *p_k,
                                                         const torchfea_handle_tensor *p_connection_point,
                                                         const torchfea_handle_tensor *p_free_direction,
                                                         torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::SingleDoFJointParameters>(
                          tensor(p_k), tensor(p_connection_point), tensor(p_free_direction))};
                  });
}

torchfea_status torchfea_create_ContactParameters(const torchfea_handle_tensor *p_penalty_distance_f,
                                                  const torchfea_handle_tensor *p_penalty_factor_f,
                                                  const torchfea_handle_tensor *p_penalty_start_g,
                                                  const torchfea_handle_tensor *p_penalty_end_g,
                                                  const torchfea_handle_tensor *p_penalty_threshold_h,
                                                  const torchfea_handle_tensor *p_penalty_ratio_h,
                                                  torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::ContactParameters>(
                          tensor(p_penalty_distance_f), tensor(p_penalty_factor_f), tensor(p_penalty_start_g),
                          tensor(p_penalty_end_g), tensor(p_penalty_threshold_h), tensor(p_penalty_ratio_h))};
                  });
}

torchfea_status torchfea_create_ContactSelfParameters(const torchfea_handle_tensor *p_penalty_distance_f,
                                                      const torchfea_handle_tensor *p_penalty_factor_f,
                                                      const torchfea_handle_tensor *p_penalty_start_g,
                                                      const torchfea_handle_tensor *p_penalty_end_g,
                                                      const torchfea_handle_tensor *p_penalty_threshold_h,
                                                      const torchfea_handle_tensor *p_penalty_ratio_h,
                                                      torchfea_handle_load_parameters **p_out_parameters)
{
    return output(p_out_parameters,
                  [&]
                  {
                      return new torchfea_handle_load_parameters{std::make_shared<torchfea::ContactSelfParameters>(
                          tensor(p_penalty_distance_f), tensor(p_penalty_factor_f), tensor(p_penalty_start_g),
                          tensor(p_penalty_end_g), tensor(p_penalty_threshold_h), tensor(p_penalty_ratio_h))};
                  });
}

torchfea_status torchfea_function_PressureParameters_get_pressure(const torchfea_handle_load_parameters *p_parameters,
                                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PressureParameters>(p_parameters).get_pressure()); });
}

torchfea_status torchfea_function_ConcentrateForceParameters_get_force(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::ConcentrateForceParameters>(p_parameters).get_force()); });
}

torchfea_status torchfea_function_MomentParameters_get_moment(const torchfea_handle_load_parameters *p_parameters,
                                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::MomentParameters>(p_parameters).get_moment()); });
}

torchfea_status torchfea_function_BodyForceParameters_get_force_density(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::BodyForceParameters>(p_parameters).get_force_density()); });
}

torchfea_status torchfea_function_PenaltyDofParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                             torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PenaltyDofParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_PenaltyDofParameters_get_target(const torchfea_handle_load_parameters *p_parameters,
                                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PenaltyDofParameters>(p_parameters).get_target()); });
}

torchfea_status torchfea_function_SpringRpRpParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                             torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::SpringRpRpParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_SpringRpRpParameters_get_rest_length(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::SpringRpRpParameters>(p_parameters);
                      const auto rest = value.get_rest_length();
                      return rest.defined() ? owned(rest) : nullptr;
                  });
}

torchfea_status torchfea_function_SpringRpPointParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::SpringRpPointParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_SpringRpPointParameters_get_point(const torchfea_handle_load_parameters *p_parameters,
                                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::SpringRpPointParameters>(p_parameters).get_point()); });
}

torchfea_status torchfea_function_SpringRpPointParameters_get_rest_length(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::SpringRpPointParameters>(p_parameters);
                      const auto rest = value.get_rest_length();
                      return rest.defined() ? owned(rest) : nullptr;
                  });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_distance_f(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_distance_f()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_factor_f(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_factor_f()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_start_g(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_start_g()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_end_g(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_end_g()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_threshold_h(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_threshold_h()); });
}

torchfea_status torchfea_function_ContactBaseParameters_get_penalty_ratio_h(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::ContactBaseParameters>(p_parameters).get_penalty_ratio_h()); });
}

torchfea_status torchfea_function_PenaltyJointParameters_get_k(const torchfea_handle_load_parameters *p_parameters,
                                                               torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::PenaltyJointParameters>(p_parameters).get_k()); });
}

torchfea_status torchfea_function_PenaltyJointParameters_get_connection_point(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::PenaltyJointParameters>(p_parameters).get_connection_point()); });
}

torchfea_status torchfea_function_SingleDoFJointParameters_get_free_direction(
    const torchfea_handle_load_parameters *p_parameters, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::SingleDoFJointParameters>(p_parameters).get_free_direction()); });
}

torchfea_status torchfea_function_LoadParameters_get_type(const torchfea_handle_load_parameters *p_parameters,
                                                          const char **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &parameters = *required(p_parameters).m_value;
                      return parameters.get_type().data();
                  });
}

void torchfea_destroy_LoadParameters(torchfea_handle_load_parameters *p_handle)
{
    delete p_handle;
}

// Static solver and results

torchfea_status torchfea_function_StaticImplicitSolver_get_linear_solver_backend(
    const torchfea_handle_static_implicit_solver *p_solver, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      thread_local std::string backend;
                      backend = required(p_solver).m_controller.get_solver().get_linear_solver_backend();
                      return backend.c_str();
                  });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_options(
    const torchfea_handle_static_implicit_solver *p_solver, torchfea_static_options *p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &options = required(p_solver).m_controller.get_solver().get_options();
                      thread_local std::vector<std::string> names;
                      thread_local std::vector<const char *> devices;
                      names.clear();
                      devices.clear();
                      for (const auto &device : options.m_worker_devices)
                      {
                          names.push_back(device.str());
                      }
                      for (const auto &name : names)
                      {
                          devices.push_back(name.c_str());
                      }
                      return static_options(options, devices.data(), devices.size());
                  });
}

torchfea_status torchfea_function_StaticImplicitSolver_add_step(torchfea_handle_static_implicit_solver *p_solver,
                                                                const torchfea_handle_work_condition *p_step,
                                                                const char *p_parent)
{
    return invoke_api(
        [&]
        {
            required(p_solver).m_controller.get_solver().add_step(
                required(p_step).m_value, p_parent ? std::optional<std::string>(name(p_parent)) : std::nullopt);
        });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_step_count(torchfea_handle_static_implicit_solver *p_solver,
                                                                      size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_solver).m_controller.get_solver().get_step_count(); });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_step_name(torchfea_handle_static_implicit_solver *p_solver,
                                                                     const size_t p_index, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      const auto &solver = required(p_solver).m_controller.get_solver();
                      return solver.get_step_name(p_index).c_str();
                  });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_result(torchfea_handle_static_implicit_solver *p_solver,
                                                                  const char *p_name,
                                                                  torchfea_handle_static_result **p_out_result)
{
    return output(p_out_result,
                  [&]
                  {
                      return new torchfea_handle_static_result{
                          required(p_solver).m_controller.get_solver().get_result(name(p_name))};
                  });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_step(const torchfea_handle_static_implicit_solver *p_solver,
                                                                const char *p_name,
                                                                torchfea_handle_work_condition **p_out_step)
{
    return output(p_out_step,
                  [&]
                  {
                      return new torchfea_handle_work_condition{
                          required(p_solver).m_controller.get_solver().get_step(name(p_name))};
                  });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_parent(
    const torchfea_handle_static_implicit_solver *p_solver, const char *p_name, const char **p_out_parent)
{
    return output(p_out_parent,
                  [&]
                  {
                      const auto &solver = required(p_solver).m_controller.get_solver();
                      const auto parent = solver.get_parent(name(p_name));
                      return parent ? solver.get_step(*parent).m_name.c_str() : nullptr;
                  });
}

torchfea_status torchfea_function_StaticResult_load(const char *p_path, torchfea_handle_static_result **p_out_result)
{
    const auto status = output(p_out_result,
                               [&]() -> torchfea_handle_static_result *
                               {
                                   auto result = torchfea::StaticResult::load(path(p_path));
                                   return result.m_work_condition.m_name.empty()
                                              ? nullptr
                                              : new torchfea_handle_static_result{std::move(result)};
                               });
    return status == TORCHFEA_OK && !*p_out_result ? fail(TORCHFEA_IO_ERROR, "Unknown result load type.") : status;
}

torchfea_status torchfea_function_StaticResult_save(const torchfea_handle_static_result *p_result, const char *p_path)
{
    return invoke_api([&] { required(p_result).m_value.save(path(p_path)); });
}

torchfea_status torchfea_function_StaticResult_get_info(const torchfea_handle_static_result *p_result,
                                                        torchfea_result_info *p_out_info)
{
    return output(p_out_info,
                  [&]
                  {
                      const auto &result = required(p_result).m_value;
                      return torchfea_result_info{result.m_work_condition.m_name.c_str(),
                                                  result.m_backend.c_str(),
                                                  p_result->m_device.c_str(),
                                                  result.m_factor,
                                                  result.m_converged,
                                                  result.m_gc.defined()};
                  });
}

torchfea_status torchfea_function_StaticResult_get_model_hash(const torchfea_handle_static_result *p_result,
                                                              const char **p_out_hash)
{
    return output(p_out_hash, [&] { return required(p_result).m_value.m_model_hash.c_str(); });
}

torchfea_status torchfea_function_StaticResult_get_accepted_condition(const torchfea_handle_static_result *p_result,
                                                                      torchfea_handle_work_condition **p_out_step)
{
    return output(p_out_step,
                  [&]
                  {
                      const auto &result = required(p_result).m_value;
                      require(result.m_gc.defined(), "The step was skipped.");
                      return new torchfea_handle_work_condition{result.get_accepted_condition()};
                  });
}

torchfea_status torchfea_function_StaticResult_get_work_condition(const torchfea_handle_static_result *p_result,
                                                                  torchfea_handle_work_condition **p_out_step)
{
    return output(p_out_step,
                  [&] { return new torchfea_handle_work_condition{required(p_result).m_value.m_work_condition}; });
}

torchfea_status torchfea_function_StaticResult_get_gc(const torchfea_handle_static_result *p_result,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_result).m_value.m_gc.clone()); });
}

void torchfea_destroy_StaticResult(torchfea_handle_static_result *p_handle)
{
    delete p_handle;
}

// Working components

torchfea_status torchfea_function_Element3D_get_surface_count(const torchfea_handle_element_3d *p_element,
                                                              size_t *p_out_count)
{
    return output(p_out_count,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Element3D>(p_element);
                      return value.get_surface_nodes().size();
                  });
}

torchfea_status torchfea_function_Element3D_get_surface_nodes(const torchfea_handle_element_3d *p_element,
                                                              size_t p_index, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Element3D>(p_element);
                      const auto faces = value.get_surface_nodes();
                      require(p_index < faces.size(), "Invalid local element face.");
                      const auto nodes = faces[p_index];
                      return owned(torch::tensor(c10::ArrayRef<int64_t>(nodes.data(), nodes.size()), torch::kLong));
                  });
}

torchfea_status torchfea_function_Element3D_get_local_rgc_indices(const torchfea_handle_element_3d *p_element,
                                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &element = borrow<const torchfea::Element3D>(p_element);
                      return owned(torchfea::BaseElement::index_tensor(element.get_local_rgc_indices()));
                  });
}

torchfea_status torchfea_function_Element3D_get_gaussian_points(const torchfea_handle_element_3d *p_element,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(borrow<const torchfea::Element3D>(p_element).get_gaussian_points()); });
}

torchfea_status torchfea_function_Element3D_get_definition(const torchfea_handle_element_3d *p_element,
                                                           torchfea_handle_element_definition **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &element = borrow<const torchfea::Element3D>(p_element);
                      return new torchfea_handle_element_definition{std::shared_ptr<const torchfea::ElementDefinition>(
                          element.shared_from_this(), &element.get_definition())};
                  });
}

torchfea_status torchfea_function_Assembly_get_part(torchfea_handle_assembly *p_assembly, const char *p_name,
                                                    torchfea_handle_part **p_out_part)
{
    return output_view(p_out_part,
                       [&]() -> auto & { return borrow<torchfea::Assembly>(p_assembly).get_part(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_const_part(const torchfea_handle_assembly *p_assembly,
                                                          const char *p_name, const torchfea_handle_part **p_out_part)
{
    return output_view(p_out_part,
                       [&]() -> auto & { return borrow<const torchfea::Assembly>(p_assembly).get_part(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_num_gc_dofs(const torchfea_handle_assembly *p_assembly,
                                                           uint64_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Assembly>(p_assembly).get_num_gc_dofs(); });
}

torchfea_status torchfea_function_Assembly_get_num_rgc_dofs(const torchfea_handle_assembly *p_assembly,
                                                            uint64_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Assembly>(p_assembly).get_num_rgc_dofs(); });
}

torchfea_status torchfea_function_Assembly_get_load_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                              const char *p_name, int64_t *p_out_start,
                                                              int64_t *p_out_end)
{
    return output_slice(
        p_out_start, p_out_end,
        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_load(name(p_name)).get_rgc_slice(); });
}

torchfea_status torchfea_function_Assembly_get_constraint_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                                    const char *p_name, int64_t *p_out_start,
                                                                    int64_t *p_out_end)
{
    return output_slice(
        p_out_start, p_out_end,
        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_constraint(name(p_name)).get_rgc_slice(); });
}

torchfea_status torchfea_function_Assembly_get_boundary_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                                  const char *p_name, int64_t *p_out_start,
                                                                  int64_t *p_out_end)
{
    return output_slice(
        p_out_start, p_out_end,
        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_boundary(name(p_name)).get_rgc_slice(); });
}

torchfea_status torchfea_function_Assembly_get_rgc_slice(const torchfea_handle_assembly *p_assembly, const char *p_name,
                                                         int64_t *p_out_start, int64_t *p_out_end)
{
    return output_slice(p_out_start, p_out_end,
                        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_rgc_slice(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_constraint_input_dofs(const torchfea_handle_assembly *p_assembly,
                                                                     const char *p_name,
                                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &constraint =
                          borrow<const torchfea::Assembly>(p_assembly).get_constraint(name(p_name));
                      return owned(torch::tensor(constraint.get_input_dofs(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_constraint_output_dofs(const torchfea_handle_assembly *p_assembly,
                                                                      const char *p_name,
                                                                      torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &constraint =
                          borrow<const torchfea::Assembly>(p_assembly).get_constraint(name(p_name));
                      return owned(torch::tensor(constraint.get_output_dofs(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_boundary_output_dofs(const torchfea_handle_assembly *p_assembly,
                                                                    const char *p_name,
                                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &boundary = borrow<const torchfea::Assembly>(p_assembly).get_boundary(name(p_name));
                      return owned(torch::tensor(boundary.get_output_dofs(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_free_rgc_indices(const torchfea_handle_assembly *p_assembly,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &assembly = borrow<const torchfea::Assembly>(p_assembly);
                      return owned(torch::tensor(assembly.get_free_rgc_indices(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_initial_gc(const torchfea_handle_assembly *p_assembly,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Assembly>(p_assembly).get_initial_gc()); });
}

torchfea_status torchfea_function_Assembly_gc_to_rgc(const torchfea_handle_assembly *p_assembly,
                                                     const torchfea_handle_tensor *p_gc,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &assembly = borrow<const torchfea::Assembly>(p_assembly);
                      return owned(assembly.gc_to_rgc(tensor(p_gc).cpu()));
                  });
}

torchfea_status torchfea_function_Instance_get_element_rgc_indices(const torchfea_handle_instance *p_instance,
                                                                   const char *p_name,
                                                                   torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      return owned(torchfea::BaseElement::index_tensor(instance.get_element_rgc_indices(name(p_name))));
                  });
}

torchfea_status torchfea_function_Instance_get_element_gc_indices(const torchfea_handle_instance *p_instance,
                                                                  const char *p_name,
                                                                  torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      return owned(torchfea::BaseElement::index_tensor(instance.get_element_gc_indices(name(p_name))));
                  });
}

torchfea_status torchfea_function_Instance_get_nodes(const torchfea_handle_instance *p_instance,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Instance>(p_instance).get_nodes()); });
}

torchfea_status torchfea_function_Assembly_prepare(torchfea_handle_assembly *p_assembly)
{
    return invoke_api([&] { borrow<torchfea::Assembly>(p_assembly).prepare(); });
}

torchfea_status torchfea_function_Assembly_get_load(torchfea_handle_assembly *p_assembly, const char *p_name,
                                                    torchfea_handle_load **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<torchfea::Assembly>(p_assembly).get_load(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_const_load(const torchfea_handle_assembly *p_assembly,
                                                          const char *p_name, const torchfea_handle_load **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<const torchfea::Assembly>(p_assembly).get_load(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_instance(torchfea_handle_assembly *p_assembly, const char *p_name,
                                                        torchfea_handle_instance **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<torchfea::Assembly>(p_assembly).get_instance(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_const_instance(const torchfea_handle_assembly *p_assembly,
                                                              const char *p_name,
                                                              const torchfea_handle_instance **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Assembly>(p_assembly).get_instance(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_reference_point(torchfea_handle_assembly *p_assembly, const char *p_name,
                                                               torchfea_handle_reference_point **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<torchfea::Assembly>(p_assembly).get_reference_point(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_const_reference_point(const torchfea_handle_assembly *p_assembly,
                                                                     const char *p_name,
                                                                     const torchfea_handle_reference_point **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Assembly>(p_assembly).get_reference_point(name(p_name)); });
}

torchfea_status torchfea_function_Part_get_nodes(const torchfea_handle_part *p_part,
                                                 torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Part>(p_part).get_nodes()); });
}

torchfea_status torchfea_function_Part_get_reference_nodes(const torchfea_handle_part *p_part,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Part>(p_part).get_reference_nodes()); });
}

torchfea_status torchfea_function_Part_set_parameters(torchfea_handle_part *p_part,
                                                      const torchfea_handle_tensor *p_nodes)
{
    return invoke_api([&]
                      { borrow<torchfea::Part>(p_part).set_parameters(torchfea::PartParameters(tensor(p_nodes))); });
}

torchfea_status torchfea_function_PartDefinition_delete_element(torchfea_handle_part_definition *p_part,
                                                                const char *p_name)
{
    return invoke_api(
        [&]
        {
            if (!required(p_part).m_value.delete_element(name(p_name)))
            {
                throw std::out_of_range("Unknown element block.");
            }
        });
}

torchfea_status torchfea_function_PartDefinition_delete_node_set(torchfea_handle_part_definition *p_part,
                                                                 const char *p_name)
{
    return invoke_api(
        [&]
        {
            if (!required(p_part).m_value.delete_node_set(name(p_name)))
            {
                throw std::out_of_range("Unknown node set.");
            }
        });
}

torchfea_status torchfea_function_PartDefinition_delete_surface(torchfea_handle_part_definition *p_part,
                                                                const char *p_name)
{
    return invoke_api(
        [&]
        {
            if (!required(p_part).m_value.delete_surface(name(p_name)))
            {
                throw std::out_of_range("Unknown surface.");
            }
        });
}

torchfea_status torchfea_function_Part_get_node_count(const torchfea_handle_part *p_part, int64_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Part>(p_part).get_node_count(); });
}

torchfea_status torchfea_function_Part_get_node_set_count(const torchfea_handle_part *p_part, size_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Part>(p_part).get_node_sets().size(); });
}

torchfea_status torchfea_function_Part_get_node_set_name(const torchfea_handle_part *p_part, size_t p_index,
                                                         const char **p_out_name)
{
    return output(p_out_name,
                  [&] { return entry_name(borrow<const torchfea::Part>(p_part).get_node_sets(), p_index); });
}

torchfea_status torchfea_function_Part_get_node_set(const torchfea_handle_part *p_part, const char *p_name,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &nodes = borrow<const torchfea::Part>(p_part).get_node_set(name(p_name));
                      return owned(torch::tensor(nodes, torch::kLong));
                  });
}

torchfea_status torchfea_function_Part_get_surface_connectivity(const torchfea_handle_part *p_part, const char *p_name,
                                                                torchfea_handle_tensor **p_out_offsets,
                                                                torchfea_handle_tensor **p_out_nodes)
{
    return output_tensors(
        std::array{p_out_offsets, p_out_nodes},
        [&]
        {
            const auto faces = borrow<const torchfea::Part>(p_part).get_surface_connectivity(name(p_name));
            std::vector<int64_t> offsets{0};
            std::vector<int64_t> nodes;
            offsets.reserve(faces.size() + 1);
            for (const auto &face : faces)
            {
                nodes.insert(nodes.end(), face.begin(), face.end());
                offsets.push_back(static_cast<int64_t>(nodes.size()));
            }
            return std::array{torch::tensor(offsets, torch::kLong), torch::tensor(nodes, torch::kLong)};
        });
}

torchfea_status torchfea_function_Element3D_get_nodal_volumes(const torchfea_handle_element_3d *p_component,
                                                              torchfea_handle_tensor **p_out_nodes,
                                                              torchfea_handle_tensor **p_out_volumes)
{
    return output_tensors(std::array{p_out_nodes, p_out_volumes},
                          [&]
                          {
                              const auto [nodes, volumes] = prepared_solid(p_component).get_nodal_volumes();
                              return std::array{nodes, volumes};
                          });
}

torchfea_status torchfea_function_Element3D_get_first_piola_stress_from_gradient(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_F,
    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &solid = prepared_solid(p_component);
                      const auto &F = deformation_gradients(p_F);
                      require(F.size(0) == solid.get_num_elements() &&
                                  F.size(1) == solid.quadrature().m_weights.numel(),
                              "Gradient dimensions must match the element and integration point counts.");
                      return owned(solid.get_first_piola_stress_from_gradient(F));
                  });
}

torchfea_status torchfea_function_MaterialsBase_strain_energy_density_C3(
    const torchfea_handle_materials_base *p_component, const torchfea_handle_tensor *p_F,
    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &material = borrow<const torchfea::MaterialsBase>(p_component);
                      return owned(material.strain_energy_density_C3(deformation_gradients(p_F)));
                  });
}

torchfea_status torchfea_function_MaterialsBase_material_Constitutive_C3(
    const torchfea_handle_materials_base *p_component, const torchfea_handle_tensor *p_F, int32_t p_tangent,
    torchfea_handle_tensor **p_out_stress, torchfea_handle_tensor **p_out_tangent)
{
    return output_tensors(
        std::array{p_out_stress, p_out_tangent},
        [&]
        {
            const auto &material = borrow<const torchfea::MaterialsBase>(p_component);
            const auto [stress, tangent] =
                material.material_Constitutive_C3(deformation_gradients(p_F), p_tangent != 0);
            return std::array{stress, p_tangent ? tangent : torch::Tensor{}};
        },
        !p_tangent);
}

torchfea_status torchfea_function_Part_get_element(torchfea_handle_part *p_part, const char *p_name,
                                                   torchfea_handle_element_3d **p_out_view)
{
    return output_view(
        p_out_view, [&]() -> auto &
        { return dynamic_cast<torchfea::Element3D &>(borrow<torchfea::Part>(p_part).get_element(name(p_name))); });
}

torchfea_status torchfea_function_Part_get_const_element(const torchfea_handle_part *p_part, const char *p_name,
                                                         const torchfea_handle_element_3d **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto &
                       {
                           return dynamic_cast<const torchfea::Element3D &>(
                               borrow<const torchfea::Part>(p_part).get_element(name(p_name)));
                       });
}

torchfea_status torchfea_function_Instance_set_parameters(torchfea_handle_instance *p_instance,
                                                          const torchfea_handle_tensor *p_translation,
                                                          const torchfea_handle_tensor *p_rotation)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::Instance>(p_instance)
                .set_parameters(torchfea::InstanceParameters(p_translation ? tensor(p_translation) : torch::Tensor{},
                                                             p_rotation ? tensor(p_rotation) : torch::Tensor{}));
        });
}

torchfea_status torchfea_function_Instance_get_translation(const torchfea_handle_instance *p_instance,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto value = borrow<const torchfea::Instance>(p_instance).get_parameters().m_translation;
                      return owned(value.defined() ? value : torch::zeros({3}, torch::kDouble));
                  });
}

torchfea_status torchfea_function_Instance_get_rotation(const torchfea_handle_instance *p_instance,
                                                        torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto value = borrow<const torchfea::Instance>(p_instance).get_parameters().m_rotation;
                      return owned(value.defined() ? value : torch::zeros({3}, torch::kDouble));
                  });
}

torchfea_status torchfea_function_ReferencePoint_set_parameters(torchfea_handle_reference_point *p_point,
                                                                const torchfea_handle_tensor *p_node)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::ReferencePoint>(p_point).set_parameters(
                torchfea::ReferencePointParameters(tensor(p_node)));
        });
}

torchfea_status torchfea_function_ReferencePoint_get_node(const torchfea_handle_reference_point *p_point,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::ReferencePoint>(p_point).get_parameters().m_node); });
}

torchfea_status torchfea_function_Element3D_get_material(torchfea_handle_element_3d *p_element, const char *p_name,
                                                         torchfea_handle_materials_base **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<torchfea::Element3D>(p_element).get_material(name(p_name)); });
}

torchfea_status torchfea_function_Element3D_get_const_material(const torchfea_handle_element_3d *p_element,
                                                               const char *p_name,
                                                               const torchfea_handle_materials_base **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Element3D>(p_element).get_material(name(p_name)); });
}

torchfea_status torchfea_function_LinearElastic_set_parameters(torchfea_handle_materials_base *p_material,
                                                               const torchfea_handle_tensor *p_young,
                                                               const torchfea_handle_tensor *p_poisson)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::LinearElasticParameters(tensor(p_young), tensor(p_poisson)));
        });
}

torchfea_status torchfea_function_LinearElastic_get_parameters(const torchfea_handle_materials_base *p_material,
                                                               torchfea_handle_tensor **p_out_young,
                                                               torchfea_handle_tensor **p_out_poisson)
{
    return output_tensors(std::array{p_out_young, p_out_poisson},
                          [&]
                          {
                              const auto params = material_view<torchfea::LinearElastic>(p_material).get_parameters();
                              return std::array{params.m_E, params.m_nu};
                          });
}

torchfea_status torchfea_function_NeoHookean_set_parameters(torchfea_handle_materials_base *p_material,
                                                            const torchfea_handle_tensor *p_mu,
                                                            const torchfea_handle_tensor *p_kappa)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::NeoHookeanParameters(tensor(p_mu), tensor(p_kappa)));
        });
}

torchfea_status torchfea_function_NeoHookeanLnJ_set_parameters(torchfea_handle_materials_base *p_material,
                                                               const torchfea_handle_tensor *p_mu,
                                                               const torchfea_handle_tensor *p_kappa)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::NeoHookeanLnJParameters(tensor(p_mu), tensor(p_kappa)));
        });
}

torchfea_status torchfea_function_MooneyRivlin_set_parameters(torchfea_handle_materials_base *p_material,
                                                              const torchfea_handle_tensor *p_c10,
                                                              const torchfea_handle_tensor *p_c01,
                                                              const torchfea_handle_tensor *p_kappa)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::MooneyRivlinParameters(tensor(p_c10), tensor(p_c01), tensor(p_kappa)));
        });
}

torchfea_status torchfea_function_Yeoh_set_parameters(torchfea_handle_materials_base *p_material,
                                                      const torchfea_handle_tensor *p_c1,
                                                      const torchfea_handle_tensor *p_c2,
                                                      const torchfea_handle_tensor *p_c3,
                                                      const torchfea_handle_tensor *p_kappa)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::YeohParameters(tensor(p_c1), tensor(p_c2), tensor(p_c3), tensor(p_kappa)));
        });
}

torchfea_status torchfea_function_Gent_set_parameters(torchfea_handle_materials_base *p_material,
                                                      const torchfea_handle_tensor *p_mu,
                                                      const torchfea_handle_tensor *p_Jm,
                                                      const torchfea_handle_tensor *p_kappa)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::GentParameters(tensor(p_mu), tensor(p_Jm), tensor(p_kappa)));
        });
}

torchfea_status torchfea_function_ArrudaBoyce_set_parameters(torchfea_handle_materials_base *p_material,
                                                             const torchfea_handle_tensor *p_mu,
                                                             const torchfea_handle_tensor *p_N,
                                                             const torchfea_handle_tensor *p_kappa)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::ArrudaBoyceParameters(tensor(p_mu), tensor(p_N), tensor(p_kappa)));
        });
}

torchfea_status torchfea_function_Ogden_set_parameters(torchfea_handle_materials_base *p_material,
                                                       const torchfea_handle_tensor *p_mu,
                                                       const torchfea_handle_tensor *p_alpha,
                                                       const torchfea_handle_tensor *p_kappa)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::MaterialsBase>(p_material)
                .set_parameters(torchfea::OgdenParameters(tensor(p_mu), tensor(p_alpha), tensor(p_kappa)));
        });
}

torchfea_status torchfea_function_NeoHookean_get_parameters(const torchfea_handle_materials_base *p_material,
                                                            torchfea_handle_tensor **p_out_mu,
                                                            torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::NeoHookean>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_kappa};
                          });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_parameters(const torchfea_handle_materials_base *p_material,
                                                               torchfea_handle_tensor **p_out_mu,
                                                               torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::NeoHookeanLnJ>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_kappa};
                          });
}

torchfea_status torchfea_function_MooneyRivlin_get_parameters(const torchfea_handle_materials_base *p_material,
                                                              torchfea_handle_tensor **p_out_c10,
                                                              torchfea_handle_tensor **p_out_c01,
                                                              torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_c10, p_out_c01, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::MooneyRivlin>(p_material).get_parameters();
                              return std::array{params.m_c10, params.m_c01, params.m_kappa};
                          });
}

torchfea_status torchfea_function_Yeoh_get_parameters(const torchfea_handle_materials_base *p_material,
                                                      torchfea_handle_tensor **p_out_c1,
                                                      torchfea_handle_tensor **p_out_c2,
                                                      torchfea_handle_tensor **p_out_c3,
                                                      torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_c1, p_out_c2, p_out_c3, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::Yeoh>(p_material).get_parameters();
                              return std::array{params.m_c1, params.m_c2, params.m_c3, params.m_kappa};
                          });
}

torchfea_status torchfea_function_Gent_get_parameters(const torchfea_handle_materials_base *p_material,
                                                      torchfea_handle_tensor **p_out_mu,
                                                      torchfea_handle_tensor **p_out_jm,
                                                      torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_jm, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::Gent>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_Jm, params.m_kappa};
                          });
}

torchfea_status torchfea_function_ArrudaBoyce_get_parameters(const torchfea_handle_materials_base *p_material,
                                                             torchfea_handle_tensor **p_out_mu,
                                                             torchfea_handle_tensor **p_out_n,
                                                             torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_n, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::ArrudaBoyce>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_N, params.m_kappa};
                          });
}

torchfea_status torchfea_function_Ogden_get_parameters(const torchfea_handle_materials_base *p_material,
                                                       torchfea_handle_tensor **p_out_mu,
                                                       torchfea_handle_tensor **p_out_alpha,
                                                       torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_alpha, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::Ogden>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_alpha, params.m_kappa};
                          });
}

// Assembly operations and systems

torchfea_status torchfea_function_Assembly_is_prepared(const torchfea_handle_assembly *p_assembly,
                                                       int32_t *p_out_prepared)
{
    return output(p_out_prepared, [&] { return borrow<const torchfea::Assembly>(p_assembly).is_prepared() ? 1 : 0; });
}

torchfea_status torchfea_function_Instance_get_selected_nodes(const torchfea_handle_instance *p_instance,
                                                              const torchfea_handle_tensor *p_indices,
                                                              torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      const auto rows = tensor(p_indices).to(instance.get_device());
                      check_instance_node_indices(instance, rows);
                      return owned(instance.get_nodes(rows));
                  });
}

torchfea_status torchfea_function_Instance_get_node_rgc_indices(const torchfea_handle_instance *p_instance,
                                                                const torchfea_handle_tensor *p_indices,
                                                                torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      const auto rows = tensor(p_indices).to(instance.get_device());
                      check_instance_node_indices(instance, rows);
                      return owned(instance.get_node_rgc_indices(rows));
                  });
}

torchfea_status torchfea_function_Instance_get_local_displacement(const torchfea_handle_instance *p_instance,
                                                                  const torchfea_handle_tensor *p_rgc,
                                                                  torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      const at::AutoGradMode guard(true);
                      return owned(instance.get_local_displacement(displacements(instance, p_rgc, false)));
                  });
}

torchfea_status torchfea_function_ReferencePoint_get_translation_indices(const torchfea_handle_reference_point *p_point,
                                                                         torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::ReferencePoint>(p_point).get_translation_indices()); });
}

torchfea_status torchfea_function_BaseLoad_has_parameters(const torchfea_handle_load *p_load, int32_t *p_out_bound)
{
    return output(p_out_bound, [&] { return borrow<const torchfea::BaseLoad>(p_load).has_parameters() ? 1 : 0; });
}

torchfea_status torchfea_function_Assembly_apply(torchfea_handle_assembly *p_component,
                                                 const torchfea_handle_work_condition *p_start,
                                                 const torchfea_handle_work_condition *p_target, const double p_alpha)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::Assembly>(p_component)
                .apply(p_start ? &p_start->m_value : nullptr, required(p_target).m_value, p_alpha);
        });
}

torchfea_status torchfea_function_Assembly_assemble_rgc_force(const torchfea_handle_assembly *p_component,
                                                              const torchfea_handle_tensor *p_gc,
                                                              torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return owned(component.assemble_rgc_force(tensor(p_gc).to(component.get_device())));
                  });
}

torchfea_status torchfea_function_Assembly_assemble_gc_force(const torchfea_handle_assembly *p_component,
                                                             const torchfea_handle_tensor *p_gc,
                                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return owned(component.assemble_gc_force(tensor(p_gc).to(component.get_device())));
                  });
}

torchfea_status torchfea_function_Assembly_total_potential_energy(const torchfea_handle_assembly *p_component,
                                                                  const torchfea_handle_tensor *p_gc,
                                                                  torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return owned(component.total_potential_energy(tensor(p_gc).to(component.get_device())));
                  });
}

torchfea_status torchfea_function_Assembly_get_rgc(const torchfea_handle_assembly *p_component,
                                                   torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Assembly>(p_component).get_rgc()); });
}

torchfea_status torchfea_function_Assembly_assemble_gc_system(const torchfea_handle_assembly *p_component,
                                                              const torchfea_handle_tensor *p_gc,
                                                              torchfea_handle_system **p_out_system)
{
    return output(p_out_system,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return new torchfea_handle_system{
                          component.assemble_gc_system(tensor(p_gc).to(component.get_device()))};
                  });
}

torchfea_status torchfea_function_Assembly_assemble_rgc_system(const torchfea_handle_assembly *p_component,
                                                               const torchfea_handle_tensor *p_gc,
                                                               torchfea_handle_system **p_out_system)
{
    return output(p_out_system,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return new torchfea_handle_system{
                          component.assemble_rgc_system(tensor(p_gc).to(component.get_device()))};
                  });
}

torchfea_status torchfea_function_Instance_get_rotation_matrix(const torchfea_handle_instance *p_component,
                                                               torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::Instance>(p_component).get_rotation_matrix()); });
}

torchfea_status torchfea_function_BaseLoad_get_parameter_values(const torchfea_handle_load *p_component,
                                                                torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::BaseLoad>(p_component).get_parameter_values()); });
}

torchfea_status torchfea_function_Instance_get_potential_energy(const torchfea_handle_instance *p_component,
                                                                const torchfea_handle_tensor *p_rgc,
                                                                torchfea_handle_tensor **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::Instance>(p_component);
                      return owned(component.get_potential_energy(displacements(component, p_rgc)));
                  });
}

torchfea_status torchfea_function_Instance_get_force(const torchfea_handle_instance *p_component,
                                                     const torchfea_handle_tensor *p_rgc,
                                                     torchfea_handle_tensor **p_out_force_indices,
                                                     torchfea_handle_tensor **p_out_force_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::Instance>(p_component);
                              const auto response = component.get_force(displacements(component, p_rgc));
                              return std::array{response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_Instance_get_force_and_tangent(const torchfea_handle_instance *p_component,
                                                                 const torchfea_handle_tensor *p_rgc,
                                                                 torchfea_handle_tensor **p_out_force_indices,
                                                                 torchfea_handle_tensor **p_out_force_values,
                                                                 torchfea_handle_tensor **p_out_indices,
                                                                 torchfea_handle_tensor **p_out_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values, p_out_indices, p_out_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::Instance>(p_component);
                              const auto response = component.get_force_and_tangent(displacements(component, p_rgc));
                              return std::array{response.m_force.m_indices.clone(), response.m_force.m_values.clone(),
                                                response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_BaseLoad_get_potential_energy(const torchfea_handle_load *p_component,
                                                                const torchfea_handle_tensor *p_rgc,
                                                                torchfea_handle_tensor **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::BaseLoad>(p_component);
                      return owned(component.get_potential_energy(displacements(component, p_rgc)));
                  });
}

torchfea_status torchfea_function_BaseLoad_get_force(const torchfea_handle_load *p_component,
                                                     const torchfea_handle_tensor *p_rgc,
                                                     torchfea_handle_tensor **p_out_force_indices,
                                                     torchfea_handle_tensor **p_out_force_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::BaseLoad>(p_component);
                              const auto response = component.get_force(displacements(component, p_rgc));
                              return std::array{response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_BaseLoad_get_force_and_tangent(const torchfea_handle_load *p_component,
                                                                 const torchfea_handle_tensor *p_rgc,
                                                                 torchfea_handle_tensor **p_out_force_indices,
                                                                 torchfea_handle_tensor **p_out_force_values,
                                                                 torchfea_handle_tensor **p_out_indices,
                                                                 torchfea_handle_tensor **p_out_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values, p_out_indices, p_out_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::BaseLoad>(p_component);
                              const auto response = component.get_force_and_tangent(displacements(component, p_rgc));
                              return std::array{response.m_force.m_indices.clone(), response.m_force.m_values.clone(),
                                                response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_Element3D_get_potential_energy(const torchfea_handle_element_3d *p_component,
                                                                 const torchfea_handle_tensor *p_displacement,
                                                                 torchfea_handle_tensor **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &component = prepared_solid(p_component);
                      return owned(component.get_potential_energy(tensor(p_displacement)));
                  });
}

torchfea_status torchfea_function_Element3D_get_force(const torchfea_handle_element_3d *p_component,
                                                      const torchfea_handle_tensor *p_displacement,
                                                      torchfea_handle_tensor **p_out_force_indices,
                                                      torchfea_handle_tensor **p_out_force_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values},
                          [&]
                          {
                              const auto &component = prepared_solid(p_component);
                              const auto response = component.get_force(tensor(p_displacement));
                              return std::array{response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_Element3D_get_force_and_tangent(const torchfea_handle_element_3d *p_component,
                                                                  const torchfea_handle_tensor *p_displacement,
                                                                  torchfea_handle_tensor **p_out_force_indices,
                                                                  torchfea_handle_tensor **p_out_force_values,
                                                                  torchfea_handle_tensor **p_out_indices,
                                                                  torchfea_handle_tensor **p_out_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values, p_out_indices, p_out_values},
                          [&]
                          {
                              const auto &component = prepared_solid(p_component);
                              const auto response = component.get_force_and_tangent(tensor(p_displacement));
                              return std::array{response.m_force.m_indices.clone(), response.m_force.m_values.clone(),
                                                response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_System_get_force(const torchfea_handle_system *p_system,
                                                   torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_system).m_value.m_force); });
}

torchfea_status torchfea_function_System_get_indices(const torchfea_handle_system *p_system,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_system).m_value.m_indices); });
}

torchfea_status torchfea_function_System_get_values(const torchfea_handle_system *p_system,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_system).m_value.m_values); });
}

void torchfea_destroy_System(torchfea_handle_system *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_Element3D_get_jacobian(const torchfea_handle_element_3d *p_component,
                                                         torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_jacobian()); });
}

torchfea_status torchfea_function_Element3D_get_gradients(const torchfea_handle_element_3d *p_component,
                                                          torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_gradients()); });
}

torchfea_status torchfea_function_Element3D_get_weights(const torchfea_handle_element_3d *p_component,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_weights()); });
}

torchfea_status torchfea_function_Element3D_get_shape_hessians(const torchfea_handle_element_3d *p_component,
                                                               torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_shape_hessians()); });
}

torchfea_status torchfea_function_Element3D_get_shape_functions(const torchfea_handle_element_3d *p_component,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_shape_functions()); });
}

torchfea_status torchfea_function_Element3D_get_deformation_gradient(const torchfea_handle_element_3d *p_component,
                                                                     const torchfea_handle_tensor *p_displacement,
                                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(prepared_solid(p_component).get_deformation_gradient(tensor(p_displacement))); });
}

torchfea_status torchfea_function_Element3D_get_strain_energy_density(const torchfea_handle_element_3d *p_component,
                                                                      const torchfea_handle_tensor *p_displacement,
                                                                      torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(prepared_solid(p_component).get_strain_energy_density(tensor(p_displacement))); });
}

torchfea_status torchfea_function_Element3D_get_first_piola_stress(const torchfea_handle_element_3d *p_component,
                                                                   const torchfea_handle_tensor *p_displacement,
                                                                   torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(prepared_solid(p_component).get_first_piola_stress(tensor(p_displacement))); });
}

torchfea_status torchfea_function_Element3D_get_num_nodes_per_element(const torchfea_handle_element_3d *p_component,
                                                                      int64_t *p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::Element3D>(p_component);
                      return component.get_num_nodes_per_element();
                  });
}

torchfea_status torchfea_function_Element3D_get_num_elements(const torchfea_handle_element_3d *p_component,
                                                             int64_t *p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::Element3D>(p_component);
                      return component.get_num_elements();
                  });
}

torchfea_status torchfea_function_LinearElastic_get_young(const torchfea_handle_materials_base *p_component,
                                                          torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::LinearElastic>(p_component).get_E()); });
}

torchfea_status torchfea_function_LinearElastic_get_poisson(const torchfea_handle_materials_base *p_component,
                                                            torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::LinearElastic>(p_component).get_nu()); });
}

torchfea_status torchfea_function_NeoHookean_get_mu(const torchfea_handle_materials_base *p_component,
                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookean>(p_component).get_mu()); });
}

torchfea_status torchfea_function_NeoHookean_get_kappa(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookean>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_mu(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookeanLnJ>(p_component).get_mu()); });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_kappa(const torchfea_handle_materials_base *p_component,
                                                          torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookeanLnJ>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_MooneyRivlin_get_c10(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::MooneyRivlin>(p_component).get_c10()); });
}

torchfea_status torchfea_function_MooneyRivlin_get_c01(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::MooneyRivlin>(p_component).get_c01()); });
}

torchfea_status torchfea_function_MooneyRivlin_get_kappa(const torchfea_handle_materials_base *p_component,
                                                         torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::MooneyRivlin>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_Yeoh_get_c1(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_c1()); });
}

torchfea_status torchfea_function_Yeoh_get_c2(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_c2()); });
}

torchfea_status torchfea_function_Yeoh_get_c3(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_c3()); });
}

torchfea_status torchfea_function_Yeoh_get_kappa(const torchfea_handle_materials_base *p_component,
                                                 torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_Gent_get_mu(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Gent>(p_component).get_mu()); });
}

torchfea_status torchfea_function_Gent_get_jm(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Gent>(p_component).get_Jm()); });
}

torchfea_status torchfea_function_Gent_get_kappa(const torchfea_handle_materials_base *p_component,
                                                 torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Gent>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_ArrudaBoyce_get_mu(const torchfea_handle_materials_base *p_component,
                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::ArrudaBoyce>(p_component).get_mu()); });
}

torchfea_status torchfea_function_ArrudaBoyce_get_n(const torchfea_handle_materials_base *p_component,
                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::ArrudaBoyce>(p_component).get_N()); });
}

torchfea_status torchfea_function_ArrudaBoyce_get_kappa(const torchfea_handle_materials_base *p_component,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::ArrudaBoyce>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_Ogden_get_mu(const torchfea_handle_materials_base *p_component,
                                               torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Ogden>(p_component).get_mu()); });
}

torchfea_status torchfea_function_Ogden_get_alpha(const torchfea_handle_materials_base *p_component,
                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Ogden>(p_component).get_alpha()); });
}

torchfea_status torchfea_function_Ogden_get_kappa(const torchfea_handle_materials_base *p_component,
                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Ogden>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_Assembly_get_device(const torchfea_handle_assembly *p_component,
                                                      const char **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      thread_local std::string device;
                      device = borrow<const torchfea::Assembly>(p_component).get_device().str();
                      return device.c_str();
                  });
}

// Sparse linear systems

torchfea_status torchfea_create_SparseSolver(const torchfea_handle_tensor *p_matrix, const char *p_backend,
                                             torchfea_handle_sparse_solver **p_out_solver)
{
    return output(p_out_solver,
                  [&]
                  {
                      return new torchfea_handle_sparse_solver{
                          torchfea::SparseSolver(tensor(p_matrix), p_backend ? name(p_backend) : "auto"), {}};
                  });
}

torchfea_status torchfea_function_SparseSolver_pardiso_diagnostic(const char **p_out_message)
{
    return output(p_out_message,
                  [&]
                  {
                      static const auto message = torchfea::SparseSolver::pardiso_diagnostic();
                      return message.c_str();
                  });
}

torchfea_status torchfea_function_SparseSolver_from_coo(const torchfea_handle_tensor *p_indices,
                                                        const torchfea_handle_tensor *p_values, const int64_t p_size,
                                                        const char *p_backend,
                                                        torchfea_handle_sparse_solver **p_out_solver)
{
    return output(p_out_solver,
                  [&]
                  {
                      return new torchfea_handle_sparse_solver{
                          torchfea::SparseSolver::from_coo(tensor(p_indices), tensor(p_values), p_size,
                                                           p_backend ? name(p_backend) : "auto"),
                          {}};
                  });
}

torchfea_status torchfea_function_SparseSolver_get_backend(torchfea_handle_sparse_solver *p_solver,
                                                           const char **p_out_backend)
{
    return output(p_out_backend,
                  [&]
                  {
                      auto &solver = required(p_solver);
                      solver.m_backend = solver.m_value.get_backend();
                      return solver.m_backend.c_str();
                  });
}

torchfea_status torchfea_function_SparseSolver_factorize(torchfea_handle_sparse_solver *p_solver)
{
    return invoke_api([&] { required(p_solver).m_value.factorize(); });
}

torchfea_status torchfea_function_SparseSolver_solve(torchfea_handle_sparse_solver *p_solver,
                                                     const torchfea_handle_tensor *p_rhs,
                                                     const torchfea_handle_tensor *p_x0, const double p_tolerance,
                                                     const int64_t p_max_iterations,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      return owned(required(p_solver).m_value.solve(
                          tensor(p_rhs), p_x0 ? tensor(p_x0) : torch::Tensor{}, p_tolerance, p_max_iterations));
                  });
}

void torchfea_destroy_SparseSolver(torchfea_handle_sparse_solver *p_handle)
{
    delete p_handle;
}

// Sensitivity analysis

torchfea_status torchfea_create_StaticSensitivityAnalyzer(const torchfea_handle_assembly_definition *p_definition,
                                                          torchfea_handle_static_sensitivity_analyzer **p_out_analyzer)
{
    return output(
        p_out_analyzer,
        [&]
        {
            return reinterpret_cast<torchfea_handle_static_sensitivity_analyzer *>(
                new torchfea::StaticSensitivityAnalyzer(borrow<const torchfea::AssemblyDefinition>(p_definition)));
        });
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_add_result(
    torchfea_handle_static_sensitivity_analyzer *p_analyzer, const torchfea_handle_static_result *p_result)
{
    return invoke_api(
        [&] { borrow<torchfea::StaticSensitivityAnalyzer>(p_analyzer).add_result(required(p_result).m_value); });
}

void torchfea_destroy_StaticSensitivityAnalyzer(torchfea_handle_static_sensitivity_analyzer *p_handle)
{
    delete reinterpret_cast<torchfea::StaticSensitivityAnalyzer *>(p_handle);
}

torchfea_status torchfea_function_StaticSensitivityState_get_assembly(
    const torchfea_handle_static_sensitivity_state *p_state, const torchfea_handle_assembly **p_out_assembly)
{
    return output(p_out_assembly,
                  [&]
                  {
                      return reinterpret_cast<const torchfea_handle_assembly *>(
                          &borrow<const torchfea::StaticSensitivityState>(p_state).get_assembly());
                  });
}

torchfea_status torchfea_function_StaticSensitivityState_get_gc(const torchfea_handle_static_sensitivity_state *p_state,
                                                                torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::StaticSensitivityState>(p_state).m_gc.clone()); });
}

torchfea_status torchfea_function_StaticSensitivityState_get_jacobian(
    const torchfea_handle_static_sensitivity_state *p_state, const char *p_name, torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor, [&]
        { return owned(borrow<const torchfea::StaticSensitivityState>(p_state).m_jacobian.at(name(p_name)).clone()); });
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobians(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps, size_t p_step_count,
    const char *const *p_loads, size_t p_load_count, torchfea_handle_jacobian **p_out_jacobian)
{
    return output(p_out_jacobian,
                  [&]
                  {
                      const auto &analyzer = borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer);
                      return new torchfea_handle_jacobian{
                          analyzer.get_jacobian(names(p_steps, p_step_count), names(p_loads, p_load_count))};
                  });
}

torchfea_status torchfea_function_Jacobian_get_block(const torchfea_handle_jacobian *p_jacobian, const char *p_step,
                                                     const char *p_load, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(required(p_jacobian).m_blocks.at(name(p_step)).at(name(p_load)).clone()); });
}

void torchfea_destroy_Jacobian(torchfea_handle_jacobian *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobian(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *p_step, const char *p_load,
    torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &analyzer = borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer);
                      const auto result = analyzer.get_jacobian({name(p_step)}, {name(p_load)});
                      return owned(result.at(p_step).at(p_load));
                  });
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps,
    const size_t p_step_count, const torchfea_handle_tensor *p_design, const torchfea_apply_design p_apply,
    const torchfea_objective p_objective, void *p_context, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      return differentiate(borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer),
                                           names(p_steps, p_step_count), nullptr, tensor(p_design), p_apply,
                                           p_objective, p_context);
                  });
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobian_sensitivity(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps,
    const size_t p_step_count, const char *const *p_loads, const size_t p_load_count,
    const torchfea_handle_tensor *p_design, const torchfea_apply_design p_apply, const torchfea_objective p_objective,
    void *p_context, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto loads = names(p_loads, p_load_count);
                      return differentiate(borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer),
                                           names(p_steps, p_step_count), &loads, tensor(p_design), p_apply, p_objective,
                                           p_context);
                  });
}
} // extern "C"
