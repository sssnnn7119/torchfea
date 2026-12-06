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

    /// Differentiates the reference polynomial along one natural-coordinate axis.
    /// @param[in] p_coefficients One row of ordered monomial coefficients per shape function.
    /// @param[in] p_dimension Number of natural-coordinate axes.
    /// @param[in] p_axis Zero-based differentiation axis.
    /// @return Coefficients in the same order and shape as the input.
    Tensor differentiate_polynomial(const Tensor &p_coefficients, int64_t p_dimension, int64_t p_axis);

    /// Evaluates ordered reference monomials at the supplied natural coordinates.
    /// @param[in] p_local Natural coordinates with the spatial dimension on the last axis.
    /// @param[in] p_terms Number of monomials to evaluate in reference-cell order.
    /// @return Monomial values with the term index on the last axis.
    Tensor polynomial_basis(const Tensor &p_local, int64_t p_terms);

    /// Collects the interpolation and quadrature data of a registered reference cell.
    /// @param[in] p_like Tensor supplying floating-point dtype and device.
    /// @param[in] p_type Registered element or surface type.
    /// @return Polynomial coefficients, natural Gauss points, quadrature weights and local face rows.
    std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>>
    reference_cell_data(const Tensor &p_like, const std::string &p_type);

    /// Builds coefficient tensors of the reference polynomial and its first two derivatives.
    /// @param[in] p_value Ordered monomial coefficients of the shape functions.
    /// @param[in] p_dimension Number of natural-coordinate axes.
    /// @return Coefficients for derivative orders zero, one and two.
    std::vector<Tensor> shape_coefficients(const Tensor &p_value, int64_t p_dimension);

    /// Evaluates shape functions and their first two natural derivatives.
    /// @param[in] p_local Natural coordinates with the spatial dimension on the last axis.
    /// @param[in] p_shapes Coefficient tensors in derivative order.
    /// @return Shape values, gradients and Hessians at the supplied points.
    std::tuple<Tensor, Tensor, Tensor> interpolate_shapes(const Tensor &p_local, at::TensorList p_shapes);
} // namespace torchfea
