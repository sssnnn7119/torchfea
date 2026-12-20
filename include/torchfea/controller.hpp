#pragma once

#include "assembly.hpp"
#include "definition.hpp"
#include "solver.hpp"

namespace torchfea::api
{
    /// Model owner and entry point for static analysis.
    class FEAController : public detail::Handle<torchfea_handle_fea_controller, torchfea_destroy_FEAController>
    {
    public:
        using Handle::Handle;

        /// Construct a controller with its own copy of a model and solver options.
        /// @param[in] p_definition Model to solve.
        /// @param[in] p_options Nonlinear solver settings and worker devices.
        explicit FEAController(const AssemblyDefinitionView &p_definition, const StaticOptions &p_options = {})
        {
            const auto devices = detail::names(p_options.m_worker_devices);
            const auto options = p_options.native(devices);
            this->m_handle.reset(detail::output<torchfea_handle_fea_controller *>(torchfea_create_FEAController,
                                                                                  p_definition.get(), &options));
        }

        /// Import a legacy model using a build with the compatibility module enabled.
        /// @param[in] p_path Required UTF-8 path to a Python or C++ model archive.
        /// @param[in] p_devices Worker device names, nullptr for zero entries.
        /// @return An owned FEAController handle.
        [[nodiscard]] static FEAController load_legacy_model(const std::string &p_path,
                                                             const std::vector<std::string> &p_devices = {})
        {
            const auto names = detail::names(p_devices);
            return FEAController(detail::output<torchfea_handle_fea_controller *>(
                torchfea_function_Compat_load_legacy_model, p_path.c_str(), names.data(), names.size()));
        }

        /// Load an archived model, optionally replacing its worker devices.
        /// @param[in] p_path Required UTF-8 file path.
        /// @param[in] p_devices Replacement device names, nullptr for zero entries.
        /// @return An owned FEAController handle.
        [[nodiscard]] static FEAController load_model(const std::string &p_path,
                                                      const std::vector<std::string> &p_devices = {})
        {
            const auto names = detail::names(p_devices);
            return FEAController(detail::output<torchfea_handle_fea_controller *>(
                torchfea_function_FEAController_load_model, p_path.c_str(), names.data(), names.size()));
        }

        /// Saves the model definition, solver options, ordered steps, parent links and load parameters in one
        /// archive.
        /// @param[in] p_path Required UTF-8 file path.
        void save_model(const std::string &p_path) const
        {
            detail::check(torchfea_function_FEAController_save_model(this->get(), p_path.c_str()));
        }

        /// Replaces the solver, dropping all steps and invalidating solver views.
        /// @param[in] p_options Solver settings and worker devices.
        void set_solver(const StaticOptions &p_options = {})
        {
            const auto devices = detail::names(p_options.m_worker_devices);
            const auto options = p_options.native(devices);
            detail::check(torchfea_function_FEAController_set_solver(this->get(), &options));
        }

        /// Borrow the definition until controller destruction.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] AssemblyDefinitionView get_definition() const &
        {
            return AssemblyDefinitionView(detail::output<const torchfea_handle_assembly_definition *>(
                torchfea_function_FEAController_get_definition, this->get()));
        }

        AssemblyDefinitionView get_definition() const && = delete;

        /// Borrow the solver until replacement or controller destruction.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] StaticImplicitSolver get_solver() &
        {
            return StaticImplicitSolver(detail::output<torchfea_handle_static_implicit_solver *>(
                torchfea_function_FEAController_get_solver, this->get()));
        }

        /// Borrow the assembly until the next initialization or controller destruction.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] MutableAssembly get_assembly() &
        {
            return MutableAssembly(
                detail::output<torchfea_handle_assembly *>(torchfea_function_FEAController_get_assembly, this->get()));
        }

        /// Freezes the definition in a new CPU assembly, numbers coordinates and expires earlier component views.
        void initialize() { detail::check(torchfea_function_FEAController_initialize(this->get())); }

        /// Solves the step tree using the solver's initial guesses. Initializes the assembly on first use.
        void solve() { detail::check(torchfea_function_FEAController_solve(this->get())); }

        /// Checks whether the working assembly has been built.
        /// @return True when the queried condition holds.
        [[nodiscard]] bool has_assembly() const
        {
            return detail::output<std::int32_t>(torchfea_function_FEAController_has_assembly, this->get()) != 0;
        }
    };

    /// Configure the native console and optional file log.
    /// @param[in] p_level Threshold for console messages.
    /// @param[in] p_path UTF-8 log path or null for console only.
    /// @param[in] p_file_level Threshold for file messages.
    inline void enable_logging(torchfea_log_level p_level, const char *p_path = nullptr,
                               torchfea_log_level p_file_level = TORCHFEA_LOG_INFO)
    {
        detail::check(torchfea_function_Logging_enable_logging(p_level, p_path, p_file_level));
    }
}
