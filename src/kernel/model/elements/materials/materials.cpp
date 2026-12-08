#include "model/elements/materials/materials.h"

#include <stdexcept>

namespace torchfea
{
    std::shared_ptr<Materials_Base> initialize_materials(int p_materials_type,
                                                         const torch::Tensor &p_materials_params)
    {
        std::shared_ptr<Materials_Base> mat_now;
        if (p_materials_type == 1)
        {
            const auto mu = p_materials_params.index({0, 0});
            const auto kappa = p_materials_params.index({0, 1});
            mat_now = std::make_shared<NeoHookean>(mu, kappa);
        }
        else if (p_materials_type == 2)
        {
            const auto E = p_materials_params.index({0, 0});
            const auto nu = p_materials_params.index({0, 1});
            mat_now = std::make_shared<LinearElastic>(E, nu);
        }
        else
        {
            throw std::invalid_argument("Unknown material type");
        }
        return mat_now;
    }
} // namespace torchfea
