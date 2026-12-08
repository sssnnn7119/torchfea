#pragma once
#include <optional>
#include <functional>
#include "io/archive.h"
#include "solver/static/solver.h"
namespace torchfea
{
    class FEAController : public Serializable
    {
      public:
        /// Creates a controller with an independent assembly and static solver.
        FEAController() = default;
        /// Copies model data with an independent solver workspace.
        /// @param[in] p_other Controller to copy.
        FEAController(const FEAController &p_other);
        /// Copies model data with an independent solver workspace.
        /// @param[in] p_other Controller to copy.
        FEAController &operator=(const FEAController &p_other);
        /// Moves the owned model and solver.
        FEAController(FEAController &&) noexcept = default;
        /// Moves the owned model and solver.
        FEAController &operator=(FEAController &&) noexcept = default;
        /// Returns the object's persistent model fields.
        Fields _serialize() const override;
        Assembly m_assembly;
        std::unique_ptr<BaseSolver> m_solver = std::make_unique<StaticImplicitSolver>();
        std::optional<std::string> m_model_hash;

        /// Returns static controls for native interfaces that explicitly configure a static solve.
        StaticImplicitSolver &static_solver();
        /// Returns the configured static controls for native archive and query interfaces.
        const StaticImplicitSolver &static_solver() const;
        /// Initializes the assembly's objects, independent coordinates and integration data.
        void initialize();
        /// Solves static equilibrium using the configured assembly and solver.
        /// @param[in] p_log Optional stream borrowed for the duration of the solve.
        /// @param[in] p_initial Starting coordinates in reduced degree-of-freedom order.
        /// @param[in] p_if_initialize Reinitializes the model or refreshes its active coordinates.
        /// @return Converged result.
        /// @throws std::runtime_error If equilibrium or factorization fails.
        StaticResult solve(std::optional<std::reference_wrapper<std::ostream>> p_log = std::nullopt,
                           const Tensor &p_initial = Tensor{}, bool p_if_initialize = true);
        /// Saves the reproducible model definition.
        /// @param[in] p_path Destination model archive.
        /// @param[in] p_include_source Includes the source snapshot used to build the library.
        /// @param[in] p_record Optional editable definition to commit with the model.
        /// @param[in] p_metadata Additional encoded archive entries supplied by the caller.
        void save_model(const std::filesystem::path &p_path, bool p_include_source = true,
                        const std::optional<ArchiveRecordInput> &p_record = std::nullopt,
                        Archive::Fields p_metadata = {}) const;
        /// Restores an archived model.
        /// @param[in] p_archive Open archive containing the native model data.
        /// @return Controller holding the archived numerical assembly and solver settings.
        static FEAController load_model(const Archive &p_archive);
    };

} // namespace torchfea
