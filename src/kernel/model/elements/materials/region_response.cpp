#include "model/elements/materials/region_response.h"
#include "model/elements/materials/isotropic.h"
#include "model/elements/materials/hyperelastic.h"
#include "model/elements/materials/linear.h"
#include <map>

namespace torchfea
{
    MaterialResponse region_response(const MaterialRegion &p_region, const Tensor &p_gradient,
                                     int64_t p_first, int64_t p_total, bool p_derivatives, bool p_tangent)
    {
        const auto points = p_gradient.size(0), count = p_gradient.size(1);
        std::vector<Tensor> parameters;
        for (size_t index = 0; index < p_region.m_parameters.size(); ++index)
        {
            auto field = p_region.m_parameters[index].to(p_gradient.options());
            if (p_region.m_law == "Ogden" && index < 2)
            {
                parameters.push_back(field);
                continue;
            }
            if (field.numel() == 1)
                field = field.reshape({1, 1});
            else if (field.dim() == 1 && field.size(0) == points)
                field = field.reshape({points, 1});
            else if (field.dim() == 1)
                field = field.unsqueeze(0);
            parameters.push_back(field.expand({points, p_total}).narrow(1, p_first, count));
        }
        if (p_region.m_law == "LinearElastic")
        {
            const auto young = parameters.at(0), nu = parameters.at(1);
            return linear_elastic_response(p_gradient.transpose(-2, -1).reshape({-1, 3, 3}),
                                           (young * nu / ((1 + nu) * (1 - 2 * nu))).reshape({-1}),
                                           (young / (2 * (1 + nu))).reshape({-1}), p_derivatives, p_tangent);
        }
        if (p_region.m_law == "NeoHookean")
            return neo_hookean_response(p_gradient.transpose(-2, -1).reshape({-1, 3, 3}),
                                        parameters.at(0).reshape({-1}), parameters.at(1).reshape({-1}),
                                        p_derivatives, p_tangent);
        MaterialResponse result;
        if (p_region.m_law == "NeoHookeanLnJ")
        {
            result.m_energy_density = neo_energy(p_gradient, parameters.at(0), parameters.at(1), true);
            if (p_derivatives)
                std::tie(result.m_stress, result.m_elasticity) =
                    neo_constitutive(p_gradient, parameters[0], parameters[1], true);
        }
        else
        {
            static const std::map<std::string, IsotropicLaw> laws{
                {"MooneyRivlin", IsotropicLaw::MooneyRivlin},
                {"Yeoh", IsotropicLaw::Yeoh},
                {"Gent", IsotropicLaw::Gent},
                {"ArrudaBoyce", IsotropicLaw::ArrudaBoyce},
                {"Ogden", IsotropicLaw::Ogden}};
            const auto law = laws.at(p_region.m_law);
            result.m_energy_density = isotropic_energy(law, parameters, p_gradient, {});
            if (p_derivatives)
                std::tie(result.m_stress, result.m_elasticity) =
                    isotropic_constitutive(law, parameters, p_gradient, {}, {});
        }
        if (p_tangent && p_derivatives)
            result.m_elasticity = result.m_elasticity.transpose(-2, -1).contiguous();
        return result;
    }
} // namespace torchfea
