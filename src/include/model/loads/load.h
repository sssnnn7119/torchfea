#pragma once
#include <string>
#include <vector>
namespace torchfea
{
    enum class LoadKind
    {
        pressure,
        body_force,
        concentrated_force,
        moment
    };
    struct Load
    {
        LoadKind m_kind;
        std::string m_instance, m_set, m_name;
        std::vector<double> m_parameters;
        int m_reference = -1;
    };
} // namespace torchfea
