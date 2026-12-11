#include "part/part.h"

#include "part/elements/dimension3/element_3d.h"
#include "part/elements/dimension3/surfaces/surfaces.h"

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <array>
#include <unordered_set>

namespace torchfea
{
    torch::Tensor Part::get_nodes() const
    {
        const auto &nodes = this->_get_parameters().m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        return this->get_parameters().m_nodes;
    }
    std::shared_ptr<const PartRuntime> Part::get_runtime() const
    {
        return this->_get_runtime();
    }
    std::vector<std::shared_ptr<const BaseSurface>> Part::get_surfaces(const std::string &p_name) const
    {
        const auto &runtime = this->_get_runtime();
        TORCH_CHECK(runtime, "Update the part before querying its reference surfaces.");
        return runtime->m_surfaces.at(p_name);
    }
    std::vector<std::vector<int64_t>> Part::get_surface_connectivity(const std::string &p_name) const
    {
        const auto &definition = this->get_definition();
        std::vector<std::vector<int64_t>> faces;
        for (const auto &[labels, surface_index] : definition.m_surfaces.at(p_name))
        {
            const std::unordered_set<int64_t> selected(labels.begin(), labels.end());
            for (const auto &[name, element] : definition.m_elements)
            {
                TORCH_CHECK(element, "Surface source element block must be valid: ", name);
                const auto &block = element->get_definition();
                TORCH_CHECK(block.m_element_labels.size() == block.m_elems.size(),
                            "Each solid connectivity row requires one element label.");
                for (std::size_t row = 0; row < block.m_element_labels.size(); ++row)
                {
                    if (!selected.contains(block.m_element_labels[row]))
                    {
                        continue;
                    }
                    const auto &surface_nodes = element->get_surface_nodes();
                    TORCH_CHECK(surface_index >= 0 &&
                                    static_cast<std::size_t>(surface_index) < surface_nodes.size(),
                                "Invalid Abaqus face index for element block: ", name);
                    std::vector<int64_t> face;
                    for (const auto node : surface_nodes[static_cast<std::size_t>(surface_index)])
                    {
                        TORCH_CHECK(node >= 0 && static_cast<std::size_t>(node) < block.m_elems[row].size(),
                                    "Solid connectivity row width must match the element type.");
                        face.push_back(block.m_elems[row].at(static_cast<std::size_t>(node)));
                    }
                    faces.push_back(std::move(face));
                }
            }
        }
        TORCH_CHECK(!faces.empty(), "Surface contains no matching element faces: ", p_name);
        return faces;
    }
    void Part::update(const std::optional<torch::Device> p_device)
    {
        const at::AutoGradMode guard(true);
        /// Original surface-family merge order.
        static constexpr std::array<int64_t, 4> family_order{3, 6, 4, 8};
        const auto &nodes = this->_get_parameters().m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        std::map<std::string, std::map<int64_t, std::vector<std::vector<int64_t>>>> selections;
        for (const auto &[name, selection] : this->get_definition().m_surfaces)
        {
            auto &groups = selections[name];
            for (auto &face : this->get_surface_connectivity(name))
            {
                const auto node_count = static_cast<int64_t>(face.size());
                TORCH_CHECK(std::find(family_order.begin(), family_order.end(), node_count) !=
                                family_order.end(),
                            "Unsupported surface interpolation type.");
                groups[node_count].push_back(std::move(face));
            }
        }
        const auto device = p_device.value_or(nodes.device());
        const auto &cached = this->_get_runtime();
        bool unchanged = cached && cached->m_nodes.is_same(nodes) &&
                         cached->m_reference_nodes.device() == device &&
                         cached->m_surfaces.size() == selections.size();
        for (const auto &[name, groups] : selections)
        {
            if (!unchanged)
            {
                break;
            }
            const auto previous = cached->m_surfaces.find(name);
            if (previous == cached->m_surfaces.end() || previous->second.size() != groups.size())
            {
                unchanged = false;
                break;
            }
            std::size_t group_index = 0;
            for (const auto node_count : family_order)
            {
                const auto group = groups.find(node_count);
                if (group == groups.end())
                {
                    continue;
                }
                const auto &connectivity = group->second;
                if (previous->second[group_index]->get_definition().m_elems != connectivity)
                {
                    unchanged = false;
                    break;
                }
                ++group_index;
            }
        }
        auto runtime = std::make_shared<PartRuntime>();
        runtime->m_nodes = nodes;
        runtime->m_reference_nodes = nodes.to(device, torch::kDouble).clone();
        for (const auto &[name, block] : this->get_definition().m_elements)
        {
            TORCH_CHECK(block, "Missing element block: ", name);
            const auto *solid = dynamic_cast<const Element3D *>(block.get());
            TORCH_CHECK(solid, "Unsupported element calculation type: ", name);
            auto element = std::make_unique<Element3D>(solid->get_definition(), solid->quadrature(),
                                                       solid->get_parameters());
            element->update(runtime->m_reference_nodes, 0);
            runtime->m_elements.push_back(std::move(element));
        }
        if (unchanged)
        {
            runtime->m_surfaces = cached->m_surfaces;
        }
        else
        {
            for (const auto &[name, groups] : selections)
            {
                auto &surfaces = runtime->m_surfaces[name];
                for (const auto node_count : family_order)
                {
                    const auto group = groups.find(node_count);
                    if (group == groups.end())
                    {
                        continue;
                    }
                    auto surface = create_surface(group->second);
                    surface->update(runtime->m_reference_nodes);
                    surfaces.push_back(std::move(surface));
                }
            }
        }
        this->_get_runtime() = std::move(runtime);
    }
}  // namespace torchfea
