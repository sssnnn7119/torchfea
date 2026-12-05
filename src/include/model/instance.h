#pragma once
#include "model/part.h"
#include <memory>
namespace torchfea
{
    struct Instance
    {
        std::string m_name;
        std::shared_ptr<const Part> m_part;
    };
} // namespace torchfea
