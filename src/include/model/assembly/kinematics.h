#pragma once
#include "types/sparse.h"
#include "utils/tensor.h"
namespace torchfea
{
    struct Kinematics
    {
        Tensor m_position;
        Sparse m_jacobian;
        // Per RP and rotation component pair: second derivative of the rotation.
        using RotationHessian = std::array<Eigen::Matrix3d, 9>;
        std::vector<RotationHessian> m_rotation_hessians;
    };

} // namespace torchfea
