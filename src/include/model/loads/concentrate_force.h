#pragma once
#include "model/loads/reference_point_load.h"

namespace torchfea
{
    /// Applies a force to the translational coordinates of a reference point.
    class ConcentrateForce final : public ReferencePointLoad
    {
      public:
        /// Selects the reference-point translation components.
        ConcentrateForce();
    };
} // namespace torchfea
