#pragma once
#include <string>
#include <vector>

namespace torchfea
{
    struct WorkCondition
    {
        // Registration order is retained for archives predating named load states.
        std::vector<std::string> m_load_names;
        std::vector<double> m_load_values;
    };
}
