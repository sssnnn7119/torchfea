#pragma once
#include <string>
#include "types/coordinates.h"
namespace torchfea
{
    struct ReferencePoint
    {
        Point m_location;
        std::string m_name;
    };
} // namespace torchfea
