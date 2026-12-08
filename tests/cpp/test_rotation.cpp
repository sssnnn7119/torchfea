#include "utils/rotation.h"

#include <torch/autograd.h>

#include <numbers>
#include <stdexcept>

namespace
{
    /// Checks a complete tensor, including its type and shape.
    void check(const torch::Tensor &p_actual, const torch::Tensor &p_expected)
    {
        TORCH_CHECK(p_actual.sizes() == p_expected.sizes());
        TORCH_CHECK(p_actual.scalar_type() == p_expected.scalar_type());
        TORCH_CHECK(torch::allclose(p_actual, p_expected, 1e-10, 1e-12));
    }

    /// Checks representations and derivatives against the independent matrix exponential.
    void test_rotation(const torch::Tensor &p_z)
    {
        const auto rotation = torchfea::Rotation::from_rotvec(p_z);
        const auto matrix = rotation.as_matrix();
        check(matrix, torch::matrix_exp(torchfea::skew_symmetric(p_z)));
        check(torchfea::Rotation::from_matrix(matrix).as_matrix(), matrix);
        check(torchfea::Rotation::from_quaternion(rotation.as_quaternion()).as_matrix(), matrix);
        check(torchfea::Rotation::from_rotvec(rotation.as_rotvec()).as_matrix(), matrix);
        check(torchfea::Rotation::from_euler(rotation.as_euler()).as_matrix(), matrix);
        check(rotation.inverse().compose(rotation).as_matrix(), torch::eye(3, p_z.options()));

        const auto z = p_z.clone().requires_grad_(true);
        const auto [value, first, second] = torchfea::Rotation::matrix_derivatives(z);
        check(value, matrix);
        const auto reference = torch::matrix_exp(torchfea::skew_symmetric(z));
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                const auto gradient = torch::autograd::grad({reference[row][column]}, {z}, {}, true, true)[0];
                check(first[row][column], gradient);
                for (int axis = 0; axis < 3; ++axis)
                {
                    check(second[row][column][axis],
                          torch::autograd::grad({gradient[axis]}, {z}, {}, true)[0]);
                }
            }
        }
    }
}

/// Runs native rotation regression cases from the Python static model.
int main()
{
    const auto opts = torch::TensorOptions().dtype(torch::kFloat64);
    const auto pi = std::numbers::pi;
    for (const auto &z : {torch::zeros({3}, opts), torch::tensor({1e-9, -2e-9, 3e-9}, opts),
                          torch::tensor({0.2, -0.3, 0.4}, opts), torch::tensor({pi, 0.0, 0.0}, opts),
                          torch::tensor({0.0, pi, 0.0}, opts), torch::tensor({0.0, 0.0, pi}, opts)})
    {
        test_rotation(z);
    }
    for (const auto pitch : {-90.0, 90.0})
    {
        const auto rotation = torchfea::Rotation::from_euler(torch::tensor({20.0, pitch, 35.0}, opts), true);
        check(torchfea::Rotation::from_euler(rotation.as_euler(true), true).as_matrix(), rotation.as_matrix());
    }
    const auto rotation = torchfea::Rotation::from_euler(torch::tensor({90.0, 0.0, 0.0}, opts), true);
    check(rotation.apply(torch::tensor({0, 1, 0})), torch::tensor({0.0, 0.0, 1.0}, opts));

    try
    {
        (void)torchfea::Rotation::from_quaternion(torch::zeros({4}, opts));
    }
    catch (const std::invalid_argument &)
    {
        return 0;
    }
    throw std::runtime_error("A zero quaternion must be rejected");
}
