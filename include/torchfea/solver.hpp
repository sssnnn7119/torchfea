#pragma once

#include "loads.hpp"

#include <map>

namespace torchfea::api
{
    /// Nonlinear solver settings with owned device names.
    struct StaticOptions
    {
        std::int32_t m_maximum_iteration;
        double m_tolerance;
        double m_initial_increment;
        double m_minimum_increment;
        double m_maximum_increment;
        double m_cutback_factor;
        double m_growth_factor;
        std::int32_t m_maximum_cutbacks;
        double m_maximum_step_length;
        std::vector<std::string> m_worker_devices;

        /// Fetch the default solver configuration from the linked library.
        StaticOptions()
            : StaticOptions(detail::output<torchfea_static_options>(torchfea_function_StaticOptions_get_defaults))
        {
        }

        /// Copy all settings, including the borrowed device names.
        /// @param[in] p_value C options with live device names.
        explicit StaticOptions(const torchfea_static_options &p_value)
            : m_maximum_iteration(p_value.m_maximum_iteration), m_tolerance(p_value.m_tolerance),
              m_initial_increment(p_value.m_initial_increment), m_minimum_increment(p_value.m_minimum_increment),
              m_maximum_increment(p_value.m_maximum_increment), m_cutback_factor(p_value.m_cutback_factor),
              m_growth_factor(p_value.m_growth_factor), m_maximum_cutbacks(p_value.m_maximum_cutbacks),
              m_maximum_step_length(p_value.m_maximum_step_length)
        {
            for (std::size_t i = 0; i < p_value.m_worker_count; ++i)
            {
                m_worker_devices.emplace_back(p_value.m_worker_devices[i]);
            }
        }

        /// Assemble the C representation for a synchronous call.
        /// @param[in] p_devices Borrowed pointers to the configured names.
        /// @return Settings valid while the name buffer remains alive.
        [[nodiscard]] torchfea_static_options native(const std::vector<const char *> &p_devices) const noexcept
        {
            return {this->m_maximum_iteration, this->m_tolerance,         this->m_initial_increment,
                    this->m_minimum_increment, this->m_maximum_increment, this->m_cutback_factor,
                    this->m_growth_factor,     this->m_maximum_cutbacks,  this->m_maximum_step_length,
                    p_devices.data(),          p_devices.size()};
        }
    };

    /// Snapshot of a work condition's convergence and backend.
    struct ResultInfo
    {
        std::string m_name;
        std::string m_backend;
        std::string m_execution_device;
        bool m_converged;
        bool m_has_gc;

        /// Copy result metadata while the source result remains alive.
        /// @param[in] p_result Borrowed C metadata.
        explicit ResultInfo(const torchfea_result_info &p_result)
            : m_name(detail::text(p_result.m_name)), m_backend(detail::text(p_result.m_backend)),
              m_execution_device(detail::text(p_result.m_execution_device)), m_converged(p_result.m_converged != 0),
              m_has_gc(p_result.m_has_gc != 0)
        {
        }
    };

    /// Converged or failed state for one step.
    class StaticResult : public detail::Handle<torchfea_handle_static_result, torchfea_destroy_StaticResult>
    {
    public:
        using Handle::Handle;

        /// Restores a result independently of a model.
        /// @param[in] p_path Required UTF-8 file path.
        /// @return An owned StaticResult handle.
        [[nodiscard]] static StaticResult load(const std::string &p_path)
        {
            return StaticResult(
                detail::output<torchfea_handle_static_result *>(torchfea_function_StaticResult_load, p_path.c_str()));
        }

        /// Writes a converged solution and its target loads. Other steps leave the path untouched.
        /// @param[in] p_path Required UTF-8 file path.
        void save(const std::string &p_path) const
        {
            detail::check(torchfea_function_StaticResult_save(this->get(), p_path.c_str()));
        }

        /// Reads convergence, load progress and execution metadata.
        /// @return A copy of the convergence information.
        [[nodiscard]] ResultInfo get_info() const
        {
            return ResultInfo(
                detail::output<torchfea_result_info>(torchfea_function_StaticResult_get_info, this->get()));
        }

        /// Retrieves the model identity recorded for this result.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_model_hash() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_StaticResult_get_model_hash, this->get()));
        }

        /// Copies the converged step's target loads. Other steps retain just the name.
        /// @return An owned WorkCondition handle.
        [[nodiscard]] WorkCondition get_work_condition() const
        {
            return WorkCondition(detail::output<torchfea_handle_work_condition *>(
                torchfea_function_StaticResult_get_work_condition, this->get()));
        }

        /// Copies the converged GC vector when m_has_gc is one.
        /// @return Gc tensor.
        [[nodiscard]] Tensor get_gc() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_StaticResult_get_gc, this->get()));
        }
    };

    /// Solver borrowed from an FEA controller.
    class StaticImplicitSolver : public detail::View<torchfea_handle_static_implicit_solver>
    {
    public:
        using View::View;

        /// Replace root-step initial guesses. An empty map clears them.
        /// @param[in] p_guesses Named reduced displacement vectors copied by the solver.
        void set_initial_guess(const std::map<std::string, Tensor> &p_guesses)
        {
            std::vector<const char *> names;
            std::vector<const torchfea_handle_tensor *> values;
            for (const auto &[name, value] : p_guesses)
            {
                names.push_back(name.c_str());
                values.push_back(value.get());
            }
            detail::check(torchfea_function_StaticImplicitSolver_set_initial_guess(this->get(), names.data(),
                                                                                   values.data(), names.size()));
        }

        /// Reports the backend of the last solved step in registration order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_linear_solver_backend() const
        {
            return detail::text(detail::output<const char *>(
                torchfea_function_StaticImplicitSolver_get_linear_solver_backend, this->get()));
        }

        /// Reads the solver settings, including worker device names.
        /// @return A copy of the solver configuration.
        [[nodiscard]] StaticOptions get_options() const
        {
            return StaticOptions(detail::output<torchfea_static_options>(
                torchfea_function_StaticImplicitSolver_get_options, this->get()));
        }

        /// Registers an independent step in the solve tree.
        /// @param[in] p_step Required step. Caller retains the handle.
        /// @param[in] p_parent Earlier step name, nullptr to start an independent root at the initial state.
        void add_step(const WorkCondition &p_step, const char *p_parent = nullptr)
        {
            detail::check(torchfea_function_StaticImplicitSolver_add_step(this->get(), p_step.get(), p_parent));
        }

        /// Counts registered work conditions.
        /// @return Step count.
        [[nodiscard]] std::size_t get_step_count() const
        {
            return detail::output<std::size_t>(torchfea_function_StaticImplicitSolver_get_step_count, this->get());
        }

        /// Reads a step name in registration order.
        /// @param[in] p_index Zero-based step index.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_step_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_StaticImplicitSolver_get_step_name,
                                                             this->get(), p_index));
        }

        /// Retains a converged solution or the status of a failed or skipped step.
        /// @param[in] p_name Required nonempty registered name.
        /// @return An owned StaticResult handle.
        [[nodiscard]] StaticResult get_result(const std::string &p_name) const
        {
            return StaticResult(detail::output<torchfea_handle_static_result *>(
                torchfea_function_StaticImplicitSolver_get_result, this->get(), p_name.c_str()));
        }

        /// Copies the named target independently of solve status.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned WorkCondition handle.
        [[nodiscard]] WorkCondition get_step(const std::string &p_name) const
        {
            return WorkCondition(detail::output<torchfea_handle_work_condition *>(
                torchfea_function_StaticImplicitSolver_get_step, this->get(), p_name.c_str()));
        }

        /// Reads the parent in the step tree.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_parent(const std::string &p_name) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_StaticImplicitSolver_get_parent,
                                                             this->get(), p_name.c_str()));
        }
    };
}
