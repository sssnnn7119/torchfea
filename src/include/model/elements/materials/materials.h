#pragma once

#include "model/elements/materials/arruda_boyce.h"
#include "model/elements/materials/gent.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/elements/materials/mooney_rivlin.h"
#include "model/elements/materials/neo_hookean_lnj.h"
#include "model/elements/materials/ogden.h"
#include "model/elements/materials/yeoh.h"

#include <memory>

namespace torchfea
{
    /// Constructs a material from the original type code and parameter row.
    [[nodiscard]] std::shared_ptr<Materials_Base> initialize_materials(int p_materials_type,
                                                                       const torch::Tensor &p_materials_params);
} // namespace torchfea
