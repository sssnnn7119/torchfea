#pragma once
#include "model/loads/reference_point_load.h"

namespace torchfea
{
    /// Applies a moment to the rotational coordinates of a reference point.
    class Moment final : public ReferencePointLoad
    {
      public:
        /// Selects the reference-point rotation components.
        Moment();
    };
} // namespace torchfea
