#include "model/elements/reference_cell.h"
#include "model/elements/base.h"
#include "model/elements/dimension3/surfaces/basesurface.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace torchfea
{
    const ReferenceCell &reference_cell(const std::string &p_name)
    {
        if (p_name.starts_with("C3D"))
            return solid_reference_cell(p_name);
        return reference_surface(p_name).reference();
    }

    const std::string &surface_name(size_t p_width)
    {
        static const std::map<size_t, std::string> names{{3, "T3"}, {4, "Q4"}, {6, "T6"}, {8, "Q8"}};
        return names.at(p_width);
    }

    std::span<const std::array<int, 3>> polynomial_powers(int p_dimension)
    {
        using Powers = std::array<int, 3>;
        static const Powers solid[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0},
                                       {0, 1, 1}, {1, 0, 1}, {2, 0, 0}, {0, 2, 0}, {0, 0, 2},
                                       {2, 1, 0}, {1, 2, 0}, {0, 2, 1}, {0, 1, 2}, {1, 0, 2},
                                       {2, 0, 1}, {1, 1, 1}, {3, 0, 0}, {0, 3, 0}, {0, 0, 3}};
        static const Powers surface[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0},
                                         {2, 0, 0}, {0, 2, 0}, {2, 1, 0}, {1, 2, 0}};
        return p_dimension == 3 ? std::span<const Powers>(solid) : std::span<const Powers>(surface);
    }

    Tensor differentiate_polynomial(const Tensor &p_coefficients, int64_t p_dimension, int64_t p_axis)
    {
        const auto powers = polynomial_powers(p_dimension);
        TORCH_CHECK_VALUE(p_axis >= 0 && p_axis < p_dimension &&
                              p_coefficients.size(-1) <= static_cast<int64_t>(powers.size()),
                          "Invalid polynomial derivative");
        auto result = at::zeros_like(p_coefficients);
        for (int term = 0; term < p_coefficients.size(-1); ++term)
        {
            auto derivative = powers[term];
            const int factor = derivative[p_axis]--;
            if (factor == 0)
                continue;
            const auto target = std::find(powers.begin(), powers.end(), derivative) - powers.begin();
            result.select(-1, target).copy_(factor * p_coefficients.select(-1, term));
        }
        return result;
    }

    Tensor polynomial_basis(const Tensor &p_local, int64_t p_terms)
    {
        const int dimension = p_local.size(-1);
        const auto powers = polynomial_powers(dimension);
        TORCH_CHECK_VALUE((dimension == 2 || dimension == 3) && p_terms > 0 &&
                              p_terms <= static_cast<int64_t>(powers.size()),
                          "Invalid interpolation coordinate shape");
        std::vector<Tensor> monomials;
        for (int term = 0; term < p_terms; ++term)
        {
            auto value = at::ones_like(p_local.select(-1, 0));
            for (int axis = 0; axis < dimension; ++axis)
                if (powers[term][axis])
                    value = value * p_local.select(-1, axis).pow(powers[term][axis]);
            monomials.push_back(value);
        }
        return at::stack(monomials, -1);
    }

    std::tuple<Tensor, Tensor, Tensor, std::vector<Tensor>> reference_cell_data(const Tensor &p_like,
                                                                      const std::string &p_type)
    {
        const auto &cell = reference_cell(p_type);
        std::vector<Tensor> rows, faces;
        for (const auto &row : cell.m_coefficients)
            rows.push_back(at::tensor(row, at::kDouble));
        for (const auto &face : cell.m_faces)
            faces.push_back(at::tensor(face, at::kLong));
        return {at::stack(rows).to(p_like.options()),
                points(cell.m_points).slice(1, 0, cell.m_dimension).to(p_like.options()),
                at::tensor(cell.m_weights, at::kDouble).to(p_like.options()), faces};
    }

    std::vector<Tensor> shape_coefficients(const Tensor &p_value, int64_t p_dimension)
    {
        std::vector<Tensor> first, second;
        for (int axis = 0; axis < p_dimension; ++axis)
        {
            first.push_back(differentiate_polynomial(p_value, p_dimension, axis));
            std::vector<Tensor> row;
            for (int other = 0; other < p_dimension; ++other)
                row.push_back(differentiate_polynomial(first.back(), p_dimension, other));
            second.push_back(at::stack(row));
        }
        return {p_value, at::stack(first), at::stack(second)};
    }

    std::tuple<Tensor, Tensor, Tensor> interpolate_shapes(const Tensor &p_local, at::TensorList p_shapes)
    {
        const auto terms = polynomial_basis(p_local, p_shapes[0].size(-1));
        return {at::einsum("am,...m->...a", {p_shapes[0], terms}),
                at::einsum("iam,...m->...ia", {p_shapes[1], terms}),
                at::einsum("ijam,...m->...ija", {p_shapes[2], terms})};
    }

    std::pair<Tensor, Tensor> ReferenceCell::shape_functions() const
    {
        const auto powers = polynomial_powers(this->m_dimension);
        const int64_t points = this->m_points.size(), width = this->m_coefficients.size();
        auto n = at::zeros({points, width}, at::kDouble);
        auto dn = at::zeros({points, this->m_dimension, width}, at::kDouble);
        auto values = n.accessor<double, 2>();
        auto gradients = dn.accessor<double, 3>();
        for (int64_t g = 0; g < points; ++g)
            for (int64_t node = 0; node < width; ++node)
                for (size_t term = 0; term < this->m_coefficients[node].size(); ++term)
                {
                    const double coefficient = this->m_coefficients[node][term];
                    if (coefficient == 0)
                        continue;
                    const auto monomial = [&](int p_derivative) {
                        double value = coefficient;
                        for (int axis = 0; axis < this->m_dimension; ++axis)
                        {
                            int power = powers[term][axis];
                            if (axis == p_derivative)
                            {
                                if (power == 0)
                                    return 0.0;
                                value *= power--;
                            }
                            value *= std::pow(this->m_points[g][axis], power);
                        }
                        return value;
                    };
                    values[g][node] += monomial(-1);
                    for (int axis = 0; axis < this->m_dimension; ++axis)
                        gradients[g][axis][node] += monomial(axis);
                }
        return {n, dn};
    }
} // namespace torchfea
