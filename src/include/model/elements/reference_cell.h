#pragma once
#include "utils/tensor.h"
#include <string>

namespace torchfea
{
    /// Natural-coordinate polynomial coefficients, integration rule and local faces (or display triangles).
    struct ReferenceCell
    {
        enum class Mapping { isoparametric, affine_tetrahedron };
        int m_dimension;
        std::vector<std::vector<double>> m_coefficients;
        std::vector<Point> m_points;
        std::vector<double> m_weights;
        std::vector<std::vector<int>> m_faces;
        Mapping m_mapping = Mapping::isoparametric;

        /// Evaluates N and its natural-coordinate gradients at all Gauss points.
        ///
        /// @return N and its natural-coordinate gradients at all Gauss points.
        std::pair<Tensor, Tensor> shape_functions() const;
    };
    /// Returns the monomial exponents for the reference interpolation.
    ///
    /// @param[in] p_dimension Number of reference-coordinate components.
    /// @return Monomial exponents for the reference interpolation.
    std::span<const std::array<int, 3>> polynomial_powers(int p_dimension);
    /// Looks up the interpolation and quadrature for a cell type.
    ///
    /// @param[in] p_name Registered name used for lookup.
    /// @return Interpolation and quadrature for a cell type.
    const ReferenceCell &reference_cell(const std::string &p_name);
    /// Resolves the surface used by the pressure load.
    ///
    /// @param[in] p_width Width.
    /// @return Surface used by the pressure load.
    const std::string &surface_name(size_t p_width);
} // namespace torchfea
