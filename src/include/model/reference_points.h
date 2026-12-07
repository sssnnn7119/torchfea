#pragma once
#include <string>
#include <utility>
#include "utils/tensor.h"
#include "model/obj_base.h"
namespace torchfea
{
    struct ReferencePoint : BaseObj
    {
        /// Creates a reference point from Cartesian values supplied by an array interface.
        /// @param[in] p_node Cartesian coordinates in model units.
        /// @param[in] p_name Reference-point name.
        ReferencePoint(Point p_node, std::string p_name)
            : ReferencePoint(at::tensor(p_node, at::kDouble), std::move(p_name)) {}

        /// Stores a named reference point in the undeformed configuration.
        /// @param[in] p_node Cartesian coordinates retaining the model's geometry derivatives.
        /// @param[in] p_name Reference-point name.
        ReferencePoint(const Tensor &p_node, std::string p_name)
            : node(p_node.to(at::kCPU, at::kDouble).reshape({3}).clone()), m_name(std::move(p_name))
        {
            _RGC_requirements = std::vector<int64_t>{6};
        }

        Tensor node; ///< Undeformed reference-point coordinates.
        std::string m_name;
    };
} // namespace torchfea
