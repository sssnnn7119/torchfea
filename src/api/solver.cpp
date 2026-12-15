#include "common.h"

#include "solver/sparse_solver.h"

struct torchfea_handle_sparse_solver
{
    torchfea::SparseSolver m_value;
    std::string m_backend;
};

using namespace torchfea::detail;

namespace
{
    /// Exposes solver settings as one C record.
    /// @param[in] p_value Native controls.
    /// @param[in] p_devices Borrowed worker names.
    /// @param[in] p_count Number of worker names.
    /// @return C options record.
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
} // namespace

extern "C"
{
torchfea_status torchfea_function_StaticOptions_get_defaults(torchfea_static_options *p_out_options)
{
    return output(p_out_options,
                  [&]
                  {
                      const torchfea::StaticOptions value;
                      return static_options(value, nullptr, 0);
                  });
}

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

torchfea_status torchfea_function_StaticImplicitSolver_set_initial_guess(
    torchfea_handle_static_implicit_solver *p_solver, const char *const *p_names,
    const torchfea_handle_tensor *const *p_values, const size_t p_count)
{
    return invoke_api(
        [&]
        {
            auto &solver = required(p_solver).m_controller.get_solver();
            require(!p_count || (p_names && p_values), "Provide a name and displacement for each root.");
            torchfea::InitialGC guesses;
            for (size_t i = 0; i < p_count; ++i)
            {
                require(guesses.emplace(name(p_names[i]), tensor(p_values[i])).second, "Duplicate root name.");
            }
            solver.set_initial_guess(std::move(guesses));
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
                      return torchfea_result_info{result.m_work_condition.m_name.c_str(), result.m_backend.c_str(),
                                                  p_result->m_device.c_str(), result.m_converged,
                                                  result.m_gc.defined()};
                  });
}

torchfea_status torchfea_function_StaticResult_get_model_hash(const torchfea_handle_static_result *p_result,
                                                              const char **p_out_hash)
{
    return output(p_out_hash, [&] { return required(p_result).m_value.m_model_hash.c_str(); });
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
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &gc = required(p_result).m_value.m_gc;
                      require(gc.defined(), "Only converged steps have a displacement vector.");
                      return owned(gc.clone());
                  });
}

void torchfea_destroy_StaticResult(torchfea_handle_static_result *p_handle)
{
    delete p_handle;
}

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
} // extern "C"
