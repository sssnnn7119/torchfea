#pragma once

#include "controller.hpp"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <string>
#include <vector>

namespace torchfea::api
{
    /// One column of a load Jacobian, identified before column selection.
    struct JacobianColumn
    {
        std::string m_step;
        std::string m_load;
        std::int64_t m_column;
    };

    /// Owned Jacobian blocks computed together for a set of equilibrium states.
    class Jacobian : public detail::Handle<torchfea_handle_jacobian, torchfea_destroy_Jacobian>
    {
    public:
        using Handle::Handle;

        /// Copy one displacement Jacobian out of the batch.
        /// @param[in] p_step Converged work condition.
        /// @param[in] p_load Registered load.
        /// @return Independent matrix of reduced displacements by load parameter.
        [[nodiscard]] Tensor get_block(const std::string &p_step, const std::string &p_load) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Jacobian_get_block, this->get(),
                                                                   p_step.c_str(), p_load.c_str()));
        }
    };

    /// Borrowed equilibrium state valid only inside the objective callback.
    class StaticSensitivityState : public detail::View<const torchfea_handle_static_sensitivity_state>
    {
    public:
        using View::View;

        /// Activate this state's loads on the shared differentiable assembly.
        /// @return Assembly borrowed until callback return. Applying another state changes the active loads.
        [[nodiscard]] Assembly apply() const
        {
            return Assembly(detail::output<const torchfea_handle_assembly *>(
                torchfea_function_StaticSensitivityState_apply, this->get()));
        }

        /// Read the reduced displacement at this equilibrium.
        /// @return Owned differentiable displacement tensor.
        [[nodiscard]] Tensor get_gc() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_StaticSensitivityState_get_gc, this->get()));
        }

        /// Read a load derivative requested for this state.
        /// @param[in] p_name Registered load.
        /// @return Differentiable matrix with selected columns in request order.
        [[nodiscard]] Tensor get_jacobian(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_StaticSensitivityState_get_jacobian, this->get(), p_name.c_str()));
        }
    };

    /// Compute Jacobians and adjoint gradients from a model and its converged steps.
    class StaticSensitivityAnalyzer
        : public detail::Handle<torchfea_handle_static_sensitivity_analyzer, torchfea_destroy_StaticSensitivityAnalyzer>
    {
    public:
        using Handle::Handle;

        /// Query the capabilities of the loaded library.
        /// @return Whether static sensitivity analysis is enabled.
        [[nodiscard]] static bool is_available()
        {
            return detail::output<std::uint8_t>(torchfea_function_StaticSensitivityAnalyzer_is_available) != 0;
        }

        /// Create an independent analyzer for one solved model.
        /// @param[in] p_definition Definition used by the solver.
        explicit StaticSensitivityAnalyzer(const AssemblyDefinitionView &p_definition)
            : Handle(detail::output<torchfea_handle_static_sensitivity_analyzer *>(
                  torchfea_create_StaticSensitivityAnalyzer, p_definition.get()))
        {
        }

        /// Register a snapshot of an equilibrium.
        /// @param[in] p_result Converged result from the same model.
        void add_result(const StaticResult &p_result)
        {
            detail::check(torchfea_function_StaticSensitivityAnalyzer_add_result(this->get(), p_result.get()));
        }

        /// Compute one displacement Jacobian.
        /// @param[in] p_step Converged work condition.
        /// @param[in] p_load Registered load.
        /// @return Matrix of reduced displacements by load parameter.
        [[nodiscard]] Tensor get_jacobian(const std::string &p_step, const std::string &p_load) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_StaticSensitivityAnalyzer_get_jacobian, this->get(), p_step.c_str(), p_load.c_str()));
        }

        /// Compute a batch of Jacobians with shared preparation.
        /// @param[in] p_steps Converged work conditions.
        /// @param[in] p_loads Registered loads. An empty list requests all loads.
        /// @return Jacobian blocks indexed by step and load.
        [[nodiscard]] Jacobian get_jacobians(const std::vector<std::string> &p_steps,
                                             const std::vector<std::string> &p_loads = {}) const
        {
            const auto steps = detail::names(p_steps);
            const auto loads = detail::names(p_loads);
            return Jacobian(detail::output<torchfea_handle_jacobian *>(
                torchfea_function_StaticSensitivityAnalyzer_get_jacobians, this->get(), steps.data(), steps.size(),
                loads.data(), loads.size()));
        }

        /// Differentiate an objective through static equilibrium.
        /// @param[in] p_steps Distinct step names in callback order.
        /// @param[in] p_design Design tensor at the solved configuration.
        /// @param[in] p_apply Bind the borrowed design leaf to the temporary definition.
        /// @param[in] p_objective Return a scalar Tensor from a span of callback-local states.
        /// @return Objective gradient with respect to the design.
        template <class Apply, class Objective>
        [[nodiscard]] Tensor get_sensitivity(const std::vector<std::string> &p_steps, const Tensor &p_design,
                                             Apply &&p_apply, Objective &&p_objective) const
        {
            return this->differentiate(torchfea_function_StaticSensitivityAnalyzer_get_sensitivity, p_steps, p_design,
                                       p_apply, p_objective);
        }

        /// Differentiate an objective that depends on full load Jacobians.
        /// @param[in] p_steps Distinct step names in callback order.
        /// @param[in] p_loads Loads requested for every step. An empty list requests displacement only.
        /// @param[in] p_design Design tensor at the solved configuration.
        /// @param[in] p_apply Bind the borrowed design leaf to the temporary definition.
        /// @param[in] p_objective Return a scalar Tensor from a span of callback-local states.
        /// @return Objective gradient with respect to the design.
        template <class Apply, class Objective>
        [[nodiscard]] Tensor get_jacobian_sensitivity(const std::vector<std::string> &p_steps,
                                                      const std::vector<std::string> &p_loads, const Tensor &p_design,
                                                      Apply &&p_apply, Objective &&p_objective) const
        {
            const auto loads = detail::names(p_loads);
            return this->differentiate(torchfea_function_StaticSensitivityAnalyzer_get_jacobian_sensitivity, p_steps,
                                       p_design, p_apply, p_objective, loads.data(), loads.size());
        }

        /// Differentiate an objective using selected Jacobian columns.
        /// @param[in] p_steps Distinct step names in callback order.
        /// @param[in] p_columns Unique step, load and zero-based parameter triples.
        /// @param[in] p_design Design tensor at the solved configuration.
        /// @param[in] p_apply Bind the borrowed design leaf to the temporary definition.
        /// @param[in] p_objective Return a scalar Tensor from states with compact Jacobian blocks.
        /// @return Objective gradient with respect to the design.
        template <class Apply, class Objective>
        [[nodiscard]] Tensor get_jacobian_column_sensitivity(const std::vector<std::string> &p_steps,
                                                             const std::vector<JacobianColumn> &p_columns,
                                                             const Tensor &p_design, Apply &&p_apply,
                                                             Objective &&p_objective) const
        {
            std::vector<const char *> steps;
            std::vector<const char *> loads;
            std::vector<std::int64_t> indices;
            for (const auto &column : p_columns)
            {
                steps.push_back(column.m_step.c_str());
                loads.push_back(column.m_load.c_str());
                indices.push_back(column.m_column);
            }
            return this->differentiate(torchfea_function_StaticSensitivityAnalyzer_get_jacobian_column_sensitivity,
                                       p_steps, p_design, p_apply, p_objective, steps.data(), loads.data(),
                                       indices.data(), indices.size());
        }

    private:
        /// Keep both callables alive synchronously and rethrow any exception after the C call returns.
        /// @param[in] p_query Sensitivity entry point.
        /// @param[in] p_steps Distinct step names in callback order.
        /// @param[in] p_design Design tensor at equilibrium.
        /// @param[in] p_apply Temporary model update callable.
        /// @param[in] p_objective Scalar objective callable.
        /// @param[in] p_selection Load or column arguments for the chosen entry point.
        /// @return Owned design gradient.
        template <class Query, class Apply, class Objective, class... Selection>
        [[nodiscard]] Tensor differentiate(Query p_query, const std::vector<std::string> &p_steps,
                                           const Tensor &p_design, Apply &p_apply, Objective &p_objective,
                                           Selection... p_selection) const
        {
            struct Callbacks
            {
                Apply &m_apply;
                Objective &m_objective;
                std::exception_ptr m_error;
            } callbacks{p_apply, p_objective, {}};

            const auto apply = [](torchfea_handle_assembly_definition *p_definition,
                                  const torchfea_handle_tensor *p_leaf, void *p_context) noexcept
            {
                auto &context = *static_cast<Callbacks *>(p_context);
                try
                {
                    auto definition = AssemblyDefinition::borrow(p_definition);
                    const auto leaf = Tensor::borrow(p_leaf);
                    context.m_apply(definition, leaf);
                    return TORCHFEA_OK;
                }
                catch (...)
                {
                    context.m_error = std::current_exception();
                    return TORCHFEA_CALLBACK_ERROR;
                }
            };
            const auto objective = [](const torchfea_handle_static_sensitivity_state *const *p_states,
                                      std::size_t p_count, void *p_context, torchfea_handle_tensor **p_out) noexcept
            {
                auto &context = *static_cast<Callbacks *>(p_context);
                try
                {
                    std::vector<StaticSensitivityState> states;
                    states.reserve(p_count);
                    for (std::size_t i = 0; i < p_count; ++i)
                    {
                        states.emplace_back(p_states[i]);
                    }
                    Tensor scalar = context.m_objective(std::span<const StaticSensitivityState>(states));
                    *p_out = scalar.release();
                    return TORCHFEA_OK;
                }
                catch (...)
                {
                    context.m_error = std::current_exception();
                    return TORCHFEA_CALLBACK_ERROR;
                }
            };

            const auto steps = detail::names(p_steps);
            torchfea_handle_tensor *gradient = nullptr;
            const auto status = p_query(this->get(), steps.data(), steps.size(), p_selection..., p_design.get(), apply,
                                        objective, &callbacks, &gradient);
            if (callbacks.m_error)
            {
                std::rethrow_exception(callbacks.m_error);
            }
            detail::check(status);
            return Tensor(gradient);
        }
    };
}
