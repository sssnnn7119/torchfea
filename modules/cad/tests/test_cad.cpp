#include "cad/history.h"
#include <cstdlib>
#include <iostream>

using namespace torchfea::cad;

int main(int argc, char **)
{
    CADHistory history(.45);
    const auto box = history.add_operation(Box(0, 0, 0, 2, 2, 2), "block");
    const auto tool = history.add_operation(Box(1, 0, 0, 2, 2, 2));
    history.add_operation(Fragment(box, tool));
    history.add_node_set("cad:vertex:1", "corner");
    history.add_surface_set("all", "skin");
    history.add_element_set("all", "domain");
    const auto copy = CADHistory::from_json(history.to_json());
    TORCH_CHECK(copy.to_json() == history.to_json());
    bool rejected = false;
    try
    {
        history.add_operation(Translate(box));
    }
    catch (const std::invalid_argument &)
    {
        rejected = true;
    }
    TORCH_CHECK(rejected, "A consumed feature cannot be reused.");

    if (argc == 1)
        return 0;
    try
    {
        const auto data = copy.mesh_data();
        TORCH_CHECK(data.m_element_sets.size() == 5);
        TORCH_CHECK(data.m_element_sets.at("domain").size() == data.m_connectivity.size(0));
        TORCH_CHECK(data.m_node_sets.at("corner").size() == 1);
        const auto part = data.to_part(2);
        TORCH_CHECK(part.m_order == 2 && part.get_elements().contains("C3D4"));
        TORCH_CHECK(part.get_surfaces().contains("skin"));
    }
    catch (const std::runtime_error &error)
    {
        if (std::string_view(error.what()).starts_with("Cannot load Gmsh") && !std::getenv("TORCHFEA_GMSH_LIBRARY"))
        {
            std::cerr << error.what() << '\n';
            return 77;
        }
        throw;
    }
    return 0;
}
