#include "part/part.h"

#include "part/elements/materials/base.h"
#include "part/elements/dimension3/surfaces/surfaces.h"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

namespace torchfea
{
    namespace
    {
        /// Extracts independent face-node rows from the original Abaqus selections.
        ///
        /// @param[in] p_definition Source element topology and named Abaqus face selections.
        /// @param[in] p_name Surface selection name in the part definition.
        /// @param[in] p_selection Element labels and local face numbers for the named surface.
        /// @return Part-local face-node rows retaining the original winding and midside ordering.
        std::vector<std::vector<int64_t>> surface_connectivity(
            const PartDefinition &p_definition, const std::string &p_name,
            const std::vector<std::pair<std::vector<int64_t>, int64_t>> &p_selection)
        {
            const auto &definition = p_definition;
            std::vector<std::vector<int64_t>> faces;
            for (const auto &[labels, surface_index] : p_selection)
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
    } // namespace

    torch::Tensor Part::get_nodes() const
    {
        const auto &nodes = this->_get_parameters().m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        return this->get_parameters().m_nodes;
    }
    std::vector<std::shared_ptr<const SurfaceRuntime>> Part::get_surfaces(const std::string &p_name, const torch::Device p_device) const
    {
        const auto &runtime = this->get_runtime(p_device);
        TORCH_CHECK(runtime, "The part has no prepared reference surfaces.");
        return runtime->m_surfaces_runtimes.at(p_name);
    }
    std::vector<std::vector<int64_t>> Part::get_surface_connectivity(const std::string &p_name) const
    {
        const auto &definition = this->get_definition();
        return surface_connectivity(definition, p_name, definition.m_surfaces.at(p_name));
    }
    void Part::build_runtimes(const std::optional<torch::Device> p_device)
    {
        this->_build_runtimes(p_device, [&](torch::Device device)
                              { return std::make_shared<PartRuntime>(this->get_definition(), this->_get_parameters(), device); });
    }
    void Part::_prepare_for_assembly(const torch::Device p_device)
    {
        auto runtime = std::make_shared<PartRuntime>(this->get_definition(), this->_get_parameters(),
                                                     p_device);
        this->_publish_runtime(p_device, std::move(runtime));
    }
    PartRuntime::PartRuntime(const PartDefinition &p_definition, const PartParameters &p_parameters,
                             const torch::Device p_device)
    {
        const auto &nodes = p_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");

        const auto device = nodes.device();
        std::unordered_map<std::shared_ptr<MaterialsBase>, std::shared_ptr<const MaterialsBaseRuntime>> materials;
        this->m_device = device;
        this->m_nodes = nodes.to(p_device, torch::kDouble).clone();
        ;

        // Build the element runtimes
        for (const auto &[name, element] : p_definition.m_elements)
        {
            TORCH_CHECK(element, "Missing element block: ", name);
            auto &material = materials[element->get_definition().m_material];
            this->m_elements_runtimes.push_back(element->create_runtime(nodes, material));
        }

        // Prepare the interpolation groups of each named Abaqus surface.
        for (const auto &[name, selection] : p_definition.m_surfaces)
        {
            auto faces = surface_connectivity(p_definition, name, selection);
            this->m_surfaces_runtimes.emplace(name, create_surface_runtimes(std::move(faces), nodes));
        }
    }
} // namespace torchfea
