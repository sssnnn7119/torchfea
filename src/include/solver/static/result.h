#pragma once
#include "io/archive.h"
#include "solver/baseresult.h"
#include "types/coordinates.h"
#include "model/assembly.h"
#include <filesystem>
#include <vector>
#include <map>
#include "solver/sparse_solver.h"
namespace torchfea
{
    class StaticResult : public BaseResult
    {
      public:
        std::vector<Point> m_displacement;
        double m_energy, m_residual;
        WorkCondition m_work_conditions;
        int m_iterations = 0;
        double m_load_factor = 1;
        double m_total_time = 0;
        std::map<std::string, Tensor> m_jacobian;
        std::map<std::string, std::vector<double>> m_time_items{
            {"assemble", {}}, {"linear", {}}, {"line_search", {}}, {"step", {}}};
        std::shared_ptr<SparseSolver> m_K_solver;
        Tensor m_K_sp;
        bool m_if_factorized = false;

        /// Stores the reduced tangent and its reusable direct factors at this equilibrium.
        /// @param[in,out] p_assembly Assembly restored to the saved work conditions.
        void factorize_stiffness_matrix(Assembly &p_assembly);
        /// Releases the cached stiffness and solver workspace.
        void remove_stored_factorization();

        /// Writes equilibrium fields and diagnostics as NumPy arrays.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @param[in] p_record Optional identities and editable load state to commit with the result.
        void save(const std::filesystem::path &p_path,
                  const std::optional<ArchiveRecordInput> &p_record = std::nullopt) const;
        /// Reads equilibrium fields and diagnostics from a native NPZ archive.
        /// @param[in] p_path Source archive path.
        /// @return Result with independently owned numerical data.
        static StaticResult load(const std::filesystem::path &p_path);
    };
} // namespace torchfea
