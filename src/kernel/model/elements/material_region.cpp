#include "model/elements/material_region.h"
#include <map>

namespace torchfea
{
    size_t material_parameter_count(const std::string &p_law)
    {
        static const std::map<std::string, size_t> counts{
            {"NeoHookean", 2}, {"NeoHookeanLnJ", 2}, {"LinearElastic", 2}, {"MooneyRivlin", 3},
            {"Yeoh", 4}, {"Gent", 3}, {"ArrudaBoyce", 3}, {"Ogden", 3}};
        const auto found = counts.find(p_law);
        if (found == counts.end())
            throw std::invalid_argument("Unknown constitutive law " + p_law);
        return found->second;
    }
}
