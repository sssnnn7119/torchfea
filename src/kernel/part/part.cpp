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
    namespace
    {
        /// Extracts independent face-node rows from the original Abaqus selections.
        ///
        /// @param[in] p_definition Source element topology and named Abaqus face selections.
        /// @param[in] p_name Surface selection name in the part definition.
        /// @return Part-local face-node rows retaining the original winding and midside ordering.
        std::vector<std::vector<int64_t>> surface_connectivity(const PartDefinition &p_definition,
                                                               const std::string &p_name)
        {
            const auto &definition = p_definition;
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
                            TORCH_CHECK(node >= 0 &&
                                            static_cast<std::size_t>(node) < block.m_elems[row].size(),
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
    }  // namespace

    torch::Tensor Part::get_nodes() const
    {
        const auto &nodes = this->_get_parameters().m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        return this->get_parameters().m_nodes;
    }
    std::vector<std::shared_ptr<const SurfaceRuntime>> Part::get_surfaces(const std::string &p_name) const
    {
        const auto &runtime = this->get_runtime();
        TORCH_CHECK(runtime, "Update the part before querying its reference surfaces.");
        return runtime->m_surfaces.at(p_name);
    }
    std::vector<std::vector<int64_t>> Part::get_surface_connectivity(const std::string &p_name) const
    {
        return surface_connectivity(this->get_definition(), p_name);
    }
    void Part::update(const std::optional<torch::Device> p_device)
    {
        const auto &parameters = this->_get_parameters();
        const auto previous =
            this->m_prepared_nodes.defined() && this->m_prepared_nodes.is_same(parameters.m_nodes)
                ? this->get_runtime()
                : std::shared_ptr<const PartRuntime>{};
        auto runtime = std::make_shared<PartRuntime>();
        runtime->update(this->get_definition(), parameters, p_device, previous);
        this->get_runtime() = std::move(runtime);
        this->m_prepared_nodes = parameters.m_nodes;
    }
    void PartRuntime::update(const PartDefinition &p_definition, const PartParameters &p_parameters,
                             const std::optional<torch::Device> p_device,
                             std::shared_ptr<const PartRuntime> p_previous)
    {
        const at::AutoGradMode guard(true);
        /// Original surface-family merge order.
        static constexpr std::array<int64_t, 4> family_order{3, 6, 4, 8};
        const auto &nodes = p_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        std::map<std::string, std::map<int64_t, std::vector<std::vector<int64_t>>>> selections;
        for (const auto &[name, selection] : p_definition.m_surfaces)
        {
            auto &groups = selections[name];
            for (auto &face : surface_connectivity(p_definition, name))
            {
                const auto node_count = static_cast<int64_t>(face.size());
                TORCH_CHECK(std::find(family_order.begin(), family_order.end(), node_count) !=
                                family_order.end(),
                            "Unsupported surface interpolation type.");
                groups[node_count].push_back(std::move(face));
            }
        }
        const auto reference_nodes =
            nodes.to(p_device.value_or(torch::Device(torch::kCPU)), torch::kDouble).clone();
        const auto device = reference_nodes.device();
        const auto &cached = p_previous;
        bool unchanged = cached && cached->m_reference_nodes.device() == device &&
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
                if (previous->second[group_index]->m_elems != connectivity)
                {
                    unchanged = false;
                    break;
                }
                ++group_index;
            }
        }
        PartRuntime runtime;
        runtime.m_reference_nodes = reference_nodes;
        for (const auto &[name, block] : p_definition.m_elements)
        {
            TORCH_CHECK(block, "Missing element block: ", name);
            const auto *solid = dynamic_cast<const Element3D *>(block.get());
            TORCH_CHECK(solid, "Unsupported element calculation type: ", name);
            auto element = std::make_unique<Element3D>(solid->get_definition(), solid->quadrature(),
                                                       solid->get_parameters());
            element->update(runtime.m_reference_nodes, 0);
            runtime.m_elements.push_back(
                std::make_unique<Element3DRuntime>(std::move(element->get_runtime())));
        }
        if (unchanged)
        {
            runtime.m_surfaces = cached->m_surfaces;
        }
        else
        {
            for (const auto &[name, groups] : selections)
            {
                auto &surfaces = runtime.m_surfaces[name];
                for (const auto node_count : family_order)
                {
                    const auto group = groups.find(node_count);
                    if (group == groups.end())
                    {
                        continue;
                    }
                    auto surface = create_surface(group->second);
                    surface->update(runtime.m_reference_nodes);
                    surfaces.push_back(std::make_shared<SurfaceRuntime>(surface->get_runtime()));
                }
            }
        }
        *this = std::move(runtime);
    }
}  // namespace torchfea
