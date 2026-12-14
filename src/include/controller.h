#pragma once

#include "assembly/assembly.h"
#include "solver/static/sensitivity_analyzer.h"
#include "solver/static/solver.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace torchfea
{
    /// Owns the assembly model and its static solver.
    class FEAController final
    {
    public:
        /// Retains the definition tree and configures the initial solver.
        ///
        /// @param[in] p_definition Complete definition tree owned by the controller.
        /// @param[in] p_options Initial static solver options.
        explicit FEAController(AssemblyDefinition p_definition, StaticOptions p_options = {});

        /// Keeps the model identity stable by disabling copy construction.
        FEAController(const FEAController &) = delete;

        /// Disallows assignment so references to the existing model remain valid.
        FEAController &operator=(const FEAController &) = delete;

        /// Destroys the solver before the assembly and its named parts.
        ~FEAController() = default;

        /// Exposes the source tree used to build the next assembly. Changes take effect on a subsequent build.
        ///
        /// @return Source definition used to construct the next assembly.
        AssemblyDefinition &get_definition() noexcept { return this->m_assembly_def; }

        /// Inspects the inputs for the next build without creating an assembly.
        ///
        /// @return Read-only source definition, available before the first solve.
        const AssemblyDefinition &get_definition() const noexcept { return this->m_assembly_def; }

        /// Checks whether the controller has built a model without triggering a build.
        ///
        /// @return Whether a model has been explicitly built or prepared for a solve.
        bool has_assembly() const noexcept { return static_cast<bool>(this->m_assembly); }

        /// Provides access to the current assembly for this analysis.
        ///
        /// @return Current assembly, borrowed until reinitialization or controller destruction.
        Assembly &get_assembly();

        /// Provides read-only access to the current assembly.
        ///
        /// @return Current assembly, borrowed until reinitialization or controller destruction.
        const Assembly &get_assembly() const;

        /// Provides access to the owned solver for named work-condition configuration.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        StaticImplicitSolver &get_solver() noexcept { return *this->m_solver; }

        /// Provides read-only access to the owned solver and its latest work-condition states.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        const StaticImplicitSolver &get_solver() const noexcept { return *this->m_solver; }

        /// Replaces the owned static solver by transferring exclusive ownership.
        ///
        /// @param[in] p_solver Required solver whose ownership is transferred with std::move.
        void set_solver(std::unique_ptr<StaticImplicitSolver> p_solver);

        /// Saves the persistent definition, solver options and ordered work-condition tree.
        ///
        /// @param[in] p_path Destination model archive.
        void save_model(const std::filesystem::path &p_path) const;

        /// Restores a model without building local_assembly tensors or solving.
        ///
        /// @param[in] p_path Source model archive.
        /// @param[in] p_devices Optional replacement workers, for example CPU on a host without CUDA.
        /// @return Controller ready for editing or solving.
        static std::shared_ptr<FEAController> load_model(const std::filesystem::path &p_path,
                                                         std::vector<torch::Device> p_devices = {});

        /// Creates a fresh CPU model from definitions, binds children and assigns coordinates.
        /// @return Model borrowed until explicit reinitialization or controller destruction.
        Assembly &initialize();

        /// Solves the controller-owned model, initializing it on first use and releasing device caches on exit.
        ///
        /// @param[in] p_gc0 Finite float64 vectors [num_gc] keyed by root work-condition name.
        ///     Omitted roots start at zero. Children inherit their parent's accepted solution.
        /// @return Accepted states in registration order, including partial and skipped steps.
        std::vector<StaticResult> solve(const InitialGC &p_gc0 = {});

        /// Provides the controller-owned entry point for load Jacobians and design sensitivities.
        ///
        /// @return Borrowed analyzer, valid for the lifetime of this controller.
        const StaticSensitivityAnalyzer &get_sensitivity_analyzer() const noexcept
        {
            return this->m_sensitivity_analyzer;
        }

    private:
        AssemblyDefinition m_assembly_def;              ///< Persistent inputs for each new analysis.
        std::shared_ptr<Assembly> m_assembly;           ///< Current model, replaced on explicit initialization.
        std::unique_ptr<StaticImplicitSolver> m_solver; ///< Solver destroyed before its model.
        StaticSensitivityAnalyzer m_sensitivity_analyzer{*this}; ///< Static postprocessing of the latest solve.
    };
} // namespace torchfea
