#pragma once
#include <string>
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
        ReferencePoint(Point p_location, std::string p_name);
        /// Returns the translation and rotation component count.
        size_t redundant_dof_count() const override;

        Point m_location{};
        std::string m_name;
    };
} // namespace torchfea
