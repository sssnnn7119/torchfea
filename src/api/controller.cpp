#include "common.h"

#ifdef TORCHFEA_ENABLE_COMPAT
#include "compat/legacy_model.h"
#endif

using namespace torchfea::detail;

namespace
{
    /// @param[in] p_devices Worker device names in slot order.
    /// @param[in] p_count Number of worker slots.
    /// @return Configured devices including repeats.
    std::vector<torch::Device> devices(const char *const *p_devices, const size_t p_count)
    {
        std::vector<torch::Device> result;
        for (const auto &device : names(p_devices, p_count))
        {
            result.emplace_back(device);
        }
        return result;
    }

    /// @param[in] p_options Native defaults when NULL or caller settings to import.
    /// @return Independent solver settings.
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
} // namespace

extern "C"
{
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
            auto solver = std::make_unique<torchfea::StaticImplicitSolver>(options(p_options));
            required(p_controller).m_value->set_solver(std::move(solver));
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
} // extern "C"
