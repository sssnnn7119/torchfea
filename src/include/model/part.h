#pragma once
#include "model/elements/element_block.h"
#include <map>
namespace torchfea
{
    struct Part
    {
        std::string m_name;
        std::vector<Point> m_nodes;
        ElementBlock m_elements;
        std::map<std::string, std::vector<int>> m_node_sets;
        std::map<std::string, std::vector<Face>> m_surfaces;
    };
} // namespace torchfea
