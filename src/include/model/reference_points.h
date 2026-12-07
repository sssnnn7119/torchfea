#pragma once
#include <string>
#include <utility>
#include "types/coordinates.h"
#include "model/obj_base.h"
namespace torchfea
{
    struct ReferencePoint : BaseObj
    {
        /// Creates a reference point for archive reconstruction.
        ReferencePoint() { _RGC_requirements = std::vector<int64_t>{6}; }
        /// Stores a named reference point in the undeformed configuration.
        /// @param[in] node Cartesian coordinates in model units.
        /// @param[in] p_name Reference-point name.
        ReferencePoint(Point node, std::string p_name)
            : node(node), m_name(std::move(p_name)) { _RGC_requirements = std::vector<int64_t>{6}; }

        Point node{};
        std::string m_name;
    };
} // namespace torchfea
