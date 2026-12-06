#include "model/elements/materials/factory.h"
#include "model/elements/materials/hyperelastic.h"
#include "model/elements/materials/isotropic.h"
#include "model/elements/materials/linear.h"
#include <map>

namespace torchfea
{
    std::unique_ptr<BaseMaterial> make_material(const ElementBlock &p_block,
                                                const std::optional<MaterialRegion> &p_region,
                                                at::Device p_device)
    {
        if (!p_region)
        {
            const auto first = at::tensor(p_block.m_first_parameter, at::kDouble).to(p_device);
            const auto second = at::tensor(p_block.m_second_parameter, at::kDouble).to(p_device);
            if (p_block.m_material == ElementBlock::Material::linear_elastic)
                return std::make_unique<LinearElastic>(first, second, LinearElastic::Parameters::lame, true);
            return std::make_unique<NeoHookean>(first, second, true);
        }

        const auto &name = p_region->m_law;
        const auto &parameters = p_region->m_parameters;
        if (name == "LinearElastic")
            return std::make_unique<LinearElastic>(parameters.at(0), parameters.at(1));
        if (name == "NeoHookean")
            return std::make_unique<NeoHookean>(parameters.at(0), parameters.at(1));
        if (name == "NeoHookeanLnJ")
            return std::make_unique<NeoHookeanLnJ>(parameters.at(0), parameters.at(1));
        static const std::map<std::string, IsotropicLaw> laws{{"MooneyRivlin", IsotropicLaw::MooneyRivlin},
                                                              {"Yeoh", IsotropicLaw::Yeoh},
                                                              {"Gent", IsotropicLaw::Gent},
                                                              {"ArrudaBoyce", IsotropicLaw::ArrudaBoyce},
                                                              {"Ogden", IsotropicLaw::Ogden}};
        return make_isotropic_material(laws.at(name), parameters);
    }
} // namespace torchfea
