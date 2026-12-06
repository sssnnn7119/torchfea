#pragma once
#include <string>
#include <utility>
#include "types/coordinates.h"
#include "model/obj_base.h"
namespace torchfea
{
    struct ReferencePoint : BaseObject
    {
        /// Creates a reference point for archive reconstruction.
        ReferencePoint() = default;
        /// Stores a named reference point in the undeformed configuration.
        /// @param[in] p_location Cartesian coordinates in model units.
        /// @param[in] p_name Reference-point name.
        ReferencePoint(Point p_location, std::string p_name)
            : m_location(p_location), m_name(std::move(p_name)) {}
        /// Returns the translation and rotation component count.
        size_t redundant_dof_count() const override { return 6; }

        Point m_location{};
        std::string m_name;
    };
} // namespace torchfea
