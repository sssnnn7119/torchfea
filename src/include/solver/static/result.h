#pragma once
#include "types/coordinates.h"
#include <filesystem>
#include <vector>
#include <memory>
namespace torchfea
{
    struct PressureAdjoint;
    class StaticResult
    {
      public:
        std::vector<double> m_generalized_coordinates;
        std::vector<Point> m_displacement;
        double m_energy, m_residual, m_total_time;
        std::vector<double> m_pressures;
        int m_iterations;
        /// Writes equilibrium fields and diagnostics as NumPy arrays.
        /// @param[in] p_path Filesystem path to the native input or archive.
        void save(const std::filesystem::path &p_path) const;
        // One entry per pressure, in assembly order. The seed is nodal dL/du.
        /// Applies the transpose of the equilibrium pressure Jacobian.
        /// @param[in] p_seed One upstream displacement gradient per node, in Cartesian order.
        /// @return Design gradient in pressure insertion order.
        std::vector<double> pressure_vjp(const std::vector<Point> &p_seed) const;
        std::shared_ptr<const PressureAdjoint> m_adjoint;
    };
} // namespace torchfea
