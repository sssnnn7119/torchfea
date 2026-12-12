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

        FEAController(const FEAController &) = delete;

        FEAController &operator=(const FEAController &) = delete;

        /// Destroys the solver before the assembly and its named parts.
        ~FEAController();

        /// @return Source definition used to construct the next assembly.
        AssemblyDefinition &get_definition() noexcept { return this->m_assembly_def; }

        /// @return Read-only source definition, available before the first solve.
        const AssemblyDefinition &get_definition() const noexcept { return this->m_assembly_def; }

        /// @return Whether a model has been explicitly built or prepared for a solve.
        bool has_assembly() const noexcept { return static_cast<bool>(this->m_assembly); }

        /// Looks up a named part model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed until the next build or solve.
        Part &get_part(const std::string &p_name);

        const Part &get_part(const std::string &p_name) const;

        /// Provides access to the current assembly for this analysis.
        ///
        /// @return Current assembly, borrowed until the next build or solve.
        Assembly &get_assembly();

        /// Provides read-only access to the current assembly.
        ///
        /// @return Current assembly, borrowed until the next build or solve.
        const Assembly &get_assembly() const;

        /// Provides access to the owned solver for named work-condition configuration.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        StaticImplicitSolver &get_solver();

        /// Provides read-only access to the owned solver and its latest work-condition states.
        ///
        /// @return Solver borrowed until replacement or controller destruction.
        const StaticImplicitSolver &get_solver() const;

        /// Replaces the owned static solver by transferring exclusive ownership.
        ///
        /// @param[in] p_solver Required solver whose ownership is transferred with std::move.
        void set_solver(std::unique_ptr<StaticImplicitSolver> p_solver);

        /// Saves the persistent definition, solver options and ordered work-condition tree.
        /// @param[in] p_path Destination model archive.
        void save_model(const std::filesystem::path &p_path) const;

        /// Restores a model without building runtime tensors or solving.
        /// @param[in] p_path Source model archive.
        /// @param[in] p_devices Optional replacement workers, for example CPU on a host without CUDA.
        /// @return Controller ready for editing or solving.
        static std::shared_ptr<FEAController> load_model(const std::filesystem::path &p_path,
                                                         std::vector<torch::Device> p_devices = {});

        /// Builds and links a fresh model for inspection or numerical preparation.
        /// @return New assembly, borrowed until the next build or solve.
        Assembly &build_assembly();

        /// Rebuilds the model and prepares the solver's worker runtimes without executing any steps.
        ///
        /// @return Prepared assembly, borrowed until the next build, initialization or solve.
        Assembly &initialize();

        /// Initializes a fresh assembly and solves the configured work-condition tree.
        ///
        /// @param[in] p_gc0 Optional root initial displacement vector, float64 on the runtime device.
        /// @return Accepted static states in registered step order, as supplied by the solver.
        std::vector<StaticResult> solve(const torch::Tensor &p_gc0 = {});

        /// @return Analyzer using the current solver's latest converged work conditions.
        const StaticSensitivityAnalyzer &get_sensitivity_analyzer() const noexcept
        {
            return this->m_sensitivity_analyzer;
        }

    private:
        AssemblyDefinition m_assembly_def;                       ///< Persistent inputs for each new analysis.
        std::shared_ptr<Assembly> m_assembly;                    ///< Current model, replaced on each build or solve.
        std::unique_ptr<StaticImplicitSolver> m_solver;          ///< Solver destroyed before its model.
        StaticSensitivityAnalyzer m_sensitivity_analyzer{*this}; ///< Static postprocessing of the latest solve.
    };
} // namespace torchfea
