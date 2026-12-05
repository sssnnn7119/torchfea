#include "utils/rotation.h"

namespace torchfea
{
    Tensor rotation(const Tensor &p_rotation_vector)
    {
        const auto axis_x = p_rotation_vector[0], axis_y = p_rotation_vector[1],
                   axis_z = p_rotation_vector[2], zero = axis_x * 0;
        const auto skew =
            at::stack({zero, -axis_z, axis_y, axis_z, zero, -axis_x, -axis_y, axis_x, zero})
                .reshape({3, 3});
        const auto squared_angle = p_rotation_vector.square().sum();
        Tensor sinc, cosc;
        if (squared_angle.item<double>() < 1e-6)
        {
            // Rodrigues coefficients in squared angle, smooth through zero.
            sinc = 1 - squared_angle / 6 + squared_angle.square() / 120;
            cosc = 0.5 - squared_angle / 24 + squared_angle.square() / 720;
        }
        else
        {
            const auto angle = squared_angle.sqrt();
            sinc = angle.sin() / angle;
            cosc = (1 - angle.cos()) / squared_angle;
        }
        return at::eye(3, p_rotation_vector.options()) + sinc * skew + cosc * skew.mm(skew);
    }
} // namespace torchfea
