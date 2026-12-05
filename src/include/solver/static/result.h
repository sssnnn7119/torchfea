#pragma once
#include "types/coordinates.h"
#include "model/work_condition.h"
#include <filesystem>
#include <vector>
namespace torchfea
{
    class StaticResult
    {
      public:
        std::vector<double> m_generalized_coordinates;
        std::vector<Point> m_displacement;
        double m_energy, m_residual, m_total_time;
        WorkCondition m_work_conditions;
        int m_iterations;
        /// Writes equilibrium fields and diagnostics as NumPy arrays.
        /// @param[in] p_path Filesystem path to the native input or archive.
        void save(const std::filesystem::path &p_path) const;
    };
} // namespace torchfea
