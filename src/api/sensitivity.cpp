#include "common.h"

using namespace torchfea::detail;

#ifdef TORCHFEA_ENABLE_SENSITIVITY
#include "sensitivity/sensitivity_analyzer.h"

/// Detached CPU Jacobian blocks grouped by work condition and load.
struct torchfea_handle_jacobian
{
    std::map<std::string, std::map<std::string, torch::Tensor>> m_blocks;
};

namespace
{
    /// @param[in] p_status Status returned by the user's callback.
    /// @param[in] p_message Context added to any callback diagnostic.
    void check_callback(const torchfea_status p_status, const char *p_message)
    {
        if (p_status != TORCHFEA_OK)
        {
            throw CallbackError(last_error[0] ? std::string(p_message) + " " + last_error : p_message);
        }
    }

    /// Adapts the C callbacks to a joint objective across selected equilibria.
    /// @param[in] p_analyzer Independent analyzer owning the input model and results.
    /// @param[in] p_steps Requested step names in callback order.
    /// @param[in] p_loads Requested Jacobians or NULL for displacement sensitivity.
    /// @param[in] p_design Design tensor at the equilibrium point.
    /// @param[in] p_apply Design callback receiving a temporary definition.
    /// @param[in] p_objective Callback returning one scalar objective.
    /// @param[in,out] p_context Opaque user data passed to both callbacks.
    /// @param[in] p_columns Optional per-step load parameter indices.
    /// @return Owned tensor containing the design gradient.
    torchfea_handle_tensor *differentiate(const torchfea::StaticSensitivityAnalyzer &p_analyzer,
                                          const std::vector<std::string> &p_steps,
                                          const std::vector<std::string> *p_loads, const torch::Tensor &p_design,
                                          const torchfea_apply_design p_apply, const torchfea_objective p_objective,
                                          void *p_context, const torchfea::JacobianColumns &p_columns = {})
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
            return owned(p_analyzer.get_jacobian_sensitivity(p_steps, *p_loads, p_design, apply, objective, p_columns));
        }
        return owned(p_analyzer.get_sensitivity(p_steps, p_design, apply, objective));
    }
} // namespace

#else
namespace
{
    /// Preserve the C ABI for clients built with sensitivity support.
    /// @param[out] p_out Optional result slot, cleared on failure.
    /// @return Module availability error.
    template <class T = void> torchfea_status sensitivity_disabled(T **p_out = nullptr)
    {
        if (p_out)
        {
            *p_out = nullptr;
        }
        return fail(TORCHFEA_RUNTIME_ERROR, "Sensitivity analysis requires TORCHFEA_ENABLE_SENSITIVITY=ON.");
    }
}
#endif

extern "C"
{
torchfea_status torchfea_function_StaticSensitivityAnalyzer_is_available(uint8_t *p_out_available)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_available, [] { return uint8_t{1}; });
#else
    return output(p_out_available, [] { return uint8_t{0}; });
#endif
}

torchfea_status torchfea_create_StaticSensitivityAnalyzer(const torchfea_handle_assembly_definition *p_definition,
                                                          torchfea_handle_static_sensitivity_analyzer **p_out_analyzer)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(
        p_out_analyzer,
        [&]
        {
            return reinterpret_cast<torchfea_handle_static_sensitivity_analyzer *>(
                new torchfea::StaticSensitivityAnalyzer(borrow<const torchfea::AssemblyDefinition>(p_definition)));
        });
#else
    return sensitivity_disabled(p_out_analyzer);
#endif
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_add_result(
    torchfea_handle_static_sensitivity_analyzer *p_analyzer, const torchfea_handle_static_result *p_result)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return invoke_api(
        [&] { borrow<torchfea::StaticSensitivityAnalyzer>(p_analyzer).add_result(required(p_result).m_value); });
#else
    return sensitivity_disabled();
#endif
}

void torchfea_destroy_StaticSensitivityAnalyzer(torchfea_handle_static_sensitivity_analyzer *p_handle)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    delete reinterpret_cast<torchfea::StaticSensitivityAnalyzer *>(p_handle);
#endif
}

torchfea_status torchfea_function_StaticSensitivityState_apply(const torchfea_handle_static_sensitivity_state *p_state,
                                                               const torchfea_handle_assembly **p_out_assembly)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_assembly,
                  [&]
                  {
                      return reinterpret_cast<const torchfea_handle_assembly *>(
                          &borrow<const torchfea::StaticSensitivityState>(p_state).apply());
                  });
#else
    return sensitivity_disabled(p_out_assembly);
#endif
}

torchfea_status torchfea_function_StaticSensitivityState_get_gc(const torchfea_handle_static_sensitivity_state *p_state,
                                                                torchfea_handle_tensor **p_out_tensor)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::StaticSensitivityState>(p_state).m_gc.clone()); });
#else
    return sensitivity_disabled(p_out_tensor);
#endif
}

torchfea_status torchfea_function_StaticSensitivityState_get_jacobian(
    const torchfea_handle_static_sensitivity_state *p_state, const char *p_name, torchfea_handle_tensor **p_out_tensor)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(
        p_out_tensor, [&]
        { return owned(borrow<const torchfea::StaticSensitivityState>(p_state).m_jacobian.at(name(p_name)).clone()); });
#else
    return sensitivity_disabled(p_out_tensor);
#endif
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobians(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps, size_t p_step_count,
    const char *const *p_loads, size_t p_load_count, torchfea_handle_jacobian **p_out_jacobian)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_jacobian,
                  [&]
                  {
                      const auto &analyzer = borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer);
                      return new torchfea_handle_jacobian{
                          analyzer.get_jacobian(names(p_steps, p_step_count), names(p_loads, p_load_count))};
                  });
#else
    return sensitivity_disabled(p_out_jacobian);
#endif
}

torchfea_status torchfea_function_Jacobian_get_block(const torchfea_handle_jacobian *p_jacobian, const char *p_step,
                                                     const char *p_load, torchfea_handle_tensor **p_out_tensor)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_tensor,
                  [&] { return owned(required(p_jacobian).m_blocks.at(name(p_step)).at(name(p_load)).clone()); });
#else
    return sensitivity_disabled(p_out_tensor);
#endif
}

void torchfea_destroy_Jacobian(torchfea_handle_jacobian *p_handle)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    delete p_handle;
#endif
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobian(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *p_step, const char *p_load,
    torchfea_handle_tensor **p_out_tensor)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &analyzer = borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer);
                      const auto result = analyzer.get_jacobian({name(p_step)}, {name(p_load)});
                      return owned(result.at(p_step).at(p_load));
                  });
#else
    return sensitivity_disabled(p_out_tensor);
#endif
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_sensitivity(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps,
    const size_t p_step_count, const torchfea_handle_tensor *p_design, const torchfea_apply_design p_apply,
    const torchfea_objective p_objective, void *p_context, torchfea_handle_tensor **p_out_tensor)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_tensor,
                  [&]
                  {
                      return differentiate(borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer),
                                           names(p_steps, p_step_count), nullptr, tensor(p_design), p_apply,
                                           p_objective, p_context);
                  });
#else
    return sensitivity_disabled(p_out_tensor);
#endif
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobian_sensitivity(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps,
    const size_t p_step_count, const char *const *p_loads, const size_t p_load_count,
    const torchfea_handle_tensor *p_design, const torchfea_apply_design p_apply, const torchfea_objective p_objective,
    void *p_context, torchfea_handle_tensor **p_out_tensor)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_tensor,
                  [&]
                  {
                      const auto loads = names(p_loads, p_load_count);
                      return differentiate(borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer),
                                           names(p_steps, p_step_count), &loads, tensor(p_design), p_apply, p_objective,
                                           p_context);
                  });
#else
    return sensitivity_disabled(p_out_tensor);
#endif
}

torchfea_status torchfea_function_StaticSensitivityAnalyzer_get_jacobian_column_sensitivity(
    const torchfea_handle_static_sensitivity_analyzer *p_analyzer, const char *const *p_steps, size_t p_step_count,
    const char *const *p_column_steps, const char *const *p_column_loads, const int64_t *p_columns,
    size_t p_column_count, const torchfea_handle_tensor *p_design, torchfea_apply_design p_apply,
    torchfea_objective p_objective, void *p_context, torchfea_handle_tensor **p_out_tensor)
{
#ifdef TORCHFEA_ENABLE_SENSITIVITY
    return output(p_out_tensor,
                  [&]
                  {
                      require(!p_column_count || (p_column_steps && p_column_loads && p_columns),
                              "Missing Jacobian column arrays.");
                      torchfea::JacobianColumns columns;
                      for (size_t i = 0; i < p_column_count; ++i)
                      {
                          columns[name(p_column_steps[i])][name(p_column_loads[i])].push_back(p_columns[i]);
                      }
                      const std::vector<std::string> loads;
                      return differentiate(borrow<const torchfea::StaticSensitivityAnalyzer>(p_analyzer),
                                           names(p_steps, p_step_count), &loads, tensor(p_design), p_apply, p_objective,
                                           p_context, columns);
                  });
#else
    return sensitivity_disabled(p_out_tensor);
#endif
}
} // extern "C"
