#pragma once
#include <string>
namespace torchfea
{
    struct Pressure
    {
        std::string m_instance, m_surface;
        double m_value;
        std::string m_name;
    };
} // namespace torchfea
