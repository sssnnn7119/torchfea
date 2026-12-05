#pragma once
#include "utils/tensor.h"
#include <string>

namespace torchfea
{
    /// Natural-coordinate polynomial coefficients, integration rule and local faces (or display triangles).
    struct ReferenceCell
    {
        int m_dimension;
        std::vector<std::vector<double>> m_coefficients;
        std::vector<Point> m_points;
        std::vector<double> m_weights;
        std::vector<std::vector<int>> m_faces;

        /// Evaluates N and its natural-coordinate gradients at all Gauss points.
        std::pair<Tensor, Tensor> shape_functions() const;
    };
    std::span<const std::array<int, 3>> polynomial_powers(int p_dimension);
    const ReferenceCell &reference_cell(const std::string &p_name);
    const std::string &surface_name(size_t p_width);
} // namespace torchfea
