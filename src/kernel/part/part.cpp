#include "part/part.h"

#include "part/elements/dimension3/surfaces/surfaces.h"

#include <cstddef>
#include <cstdint>
#include <unordered_set>

namespace torchfea
{
    namespace
    {
        /// Extracts independent face-node rows from the original Abaqus selections.
        ///
        /// @param[in] p_part Source element topology and named Abaqus face selections.
        /// @param[in] p_name Surface selection name in the part definition.
        /// @param[in] p_selection Element labels and local face numbers for the named surface.
        /// @return Part-local face-node rows retaining the original winding and midside ordering.
        std::vector<std::vector<int64_t>> surface_connectivity(
            const Part &p_part, const std::string &p_name,
            const std::vector<std::pair<std::vector<int64_t>, int64_t>> &p_selection)
        {
            const auto &definition = p_part.get_definition();
            std::vector<std::vector<int64_t>> faces;
            for (const auto &[labels, surface_index] : p_selection)
            {
                const std::unordered_set<int64_t> selected(labels.begin(), labels.end());
                for (const auto &[name, block] : definition.m_elements_def)
                {
                    TORCH_CHECK(block->m_element_labels.size() == block->m_elems.size(),
                                "Each solid connectivity row requires one element label.");
                    for (std::size_t row = 0; row < block->m_element_labels.size(); ++row)
                    {
                        if (!selected.contains(block->m_element_labels[row]))
                        {
                            continue;
                        }
                        const auto &surface_nodes = p_part.get_element(name).get_surface_nodes();
                        TORCH_CHECK(surface_index >= 0 &&
                                        static_cast<std::size_t>(surface_index) < surface_nodes.size(),
                                    "Invalid Abaqus face index for element block: ", name);
                        std::vector<int64_t> face;
                        for (const auto node : surface_nodes[static_cast<std::size_t>(surface_index)])
                        {
                            TORCH_CHECK(node >= 0 &&
                                            static_cast<std::size_t>(node) < block->m_elems[row].size(),
                                        "Solid connectivity row width must match the element type.");
                            face.push_back(block->m_elems[row].at(static_cast<std::size_t>(node)));
                        }
                        faces.push_back(std::move(face));
                    }
                }
            }
            TORCH_CHECK(!faces.empty(), "Surface contains no matching element faces: ", p_name);
            return faces;
        }
    } // namespace

    std::shared_ptr<Part> PartDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<PartDefinition>(*this);
        }
        return std::shared_ptr<Part>(new Part(std::move(definition)));
    }

    PartRuntime::PartRuntime(const PartParameters &p_parameters, const torch::Device p_device)
    {
        const auto &nodes = p_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        this->m_nodes = nodes.to(p_device, torch::kDouble).clone();
        this->m_device = this->m_nodes.device();
    }

    PartRuntime &Part::get_runtime(torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const PartRuntime &Part::get_runtime(torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const PartRuntime> Part::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    torch::Tensor Part::get_nodes() const
    {
        const auto &nodes = this->m_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        return this->get_parameters().m_nodes;
    }

    std::vector<std::shared_ptr<const SurfaceRuntime>> Part::get_surfaces(const std::string &p_name, const torch::Device p_device) const
    {
        const auto &runtime = this->get_runtime(p_device);
        return runtime.m_surfaces_runtime.at(p_name);
    }

    std::vector<std::vector<int64_t>> Part::get_surface_connectivity(const std::string &p_name) const
    {
        const auto &definition = this->get_definition();
        return surface_connectivity(*this, p_name, definition.m_surfaces.at(p_name));
    }

    std::shared_ptr<const PartRuntime> Part::build_runtimes(const torch::Device p_device)
    {
        const auto runtime = std::make_shared<Runtime>(this->m_parameters, resolve_device(p_device));
        runtime->m_node_sets = this->get_definition().m_node_sets;
        for (auto &[name, element] : this->m_elements)
        {
            runtime->m_elements_runtime.emplace(name, element->build_runtimes(runtime->m_nodes, 0));
        }
        for (auto &[name, group] : this->m_surfaces)
        {
            auto &surfaces = runtime->m_surfaces_runtime[name];
            for (auto &surface : group)
            {
                surfaces.push_back(surface->build_runtimes(runtime->m_nodes));
            }
        }
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return runtime;
    }

    void Part::bind_parents()
    {
        for (auto &[name, element] : this->m_elements)
        {
            element->bind_parent(this->weak_from_this());
        }
        for (auto &[name, surfaces] : this->m_surfaces)
        {
            for (auto &surface : surfaces)
            {
                surface->bind_parent(this->weak_from_this());
            }
        }
    }

    void Part::clear_runtimes()
    {
        this->m_runtimes.clear();
        for (auto &[name, element] : this->m_elements)
        {
            element->clear_runtimes();
        }
        for (auto &[name, surfaces] : this->m_surfaces)
        {
            for (auto &surface : surfaces)
            {
                surface->clear_runtimes();
            }
        }
    }

    Part::Part(std::shared_ptr<const PartDefinition> p_definition) : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
        for (const auto &[name, block] : this->m_definiition->m_elements_def)
        {
            TORCH_CHECK(block, "Missing element definition: ", name);
            this->m_elements.emplace(name, block->create_component());
        }
        for (const auto &[name, selection] : this->m_definiition->m_surfaces)
        {
            auto faces = surface_connectivity(*this, name, selection);
            auto &group = this->m_surfaces[name];
            for (auto &definition : create_surface_definitions(std::move(faces)))
            {
                group.push_back(definition->create_component());
            }
        }
    }

    void Part::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected PartParameters.");
        this->set_parameters(*parameters);
    }
} // namespace torchfea
