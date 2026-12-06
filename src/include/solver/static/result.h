#pragma once
#include "io/archive.h"
#include "solver/baseresult.h"
#include "types/coordinates.h"
#include "model/work_condition.h"
#include <filesystem>
#include <vector>
namespace torchfea
{
    class StaticResult : public BaseResult
    {
      public:
        std::vector<double> m_generalized_coordinates;
        std::vector<Point> m_displacement;
        double m_energy, m_residual;
        WorkCondition m_work_conditions;
        int m_iterations = 0;
        bool m_converged = true;
        double m_load_factor = 1;
        std::array<std::vector<double>, 4> m_time_items; // assemble, linear, line_search, step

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
