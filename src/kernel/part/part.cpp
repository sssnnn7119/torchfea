#include "part/part.h"

#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/dimension3/surfaces/surfaces.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_set>

namespace torchfea
{
    namespace
    {
        /// Local edge endpoints in Abaqus midside-node order.
        constexpr std::pair<int64_t, int64_t> tetrahedron_edges[]{
            {0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
        constexpr std::pair<int64_t, int64_t> wedge_edges[]{
            {0, 1}, {1, 2}, {0, 2}, {3, 4}, {4, 5}, {3, 5}, {0, 3}, {1, 4}, {2, 5}};
        constexpr std::pair<int64_t, int64_t> hexahedron_edges[]{
            {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

        /// Target block and local edge ordering for one linear solid type.
        struct QuadraticBlock
        {
            std::shared_ptr<ElementDefinition> m_definition; ///< New topology with the original labels and material.
            std::span<const std::pair<int64_t, int64_t>> m_edges; ///< Local endpoints in midside-node order.
            std::size_t m_corners; ///< Expected number of linear nodes.
        };

        /// @param[in] p_block Original element definition.
        /// @return Empty quadratic connectivity for a linear solid, or no target for other blocks.
        QuadraticBlock quadratic_block(const ElementDefinition &p_block)
        {
            const auto &labels = p_block.m_element_labels;
            const auto &material = p_block.m_material_def;
            std::vector<std::vector<int64_t>> rows;
            if (dynamic_cast<const C3D4Definition *>(&p_block))
            {
                return {std::make_shared<C3D10Definition>(labels, std::move(rows), material),
                        tetrahedron_edges, C3D4::m_num_nodes_per_elem};
            }
            if (dynamic_cast<const C3D6Definition *>(&p_block))
            {
                return {std::make_shared<C3D15Definition>(labels, std::move(rows), material),
                        wedge_edges, C3D6::m_num_nodes_per_elem};
            }
            if (dynamic_cast<const C3D8Definition *>(&p_block))
            {
                return {std::make_shared<C3D20Definition>(labels, std::move(rows), material),
                        hexahedron_edges, C3D8::m_num_nodes_per_elem};
            }
            return {};
        }

        /// Preserves existing midside nodes where linear and quadratic blocks meet.
        ///
        /// @param[in] p_definition Source blocks and original node coordinates.
        /// @param[in,out] p_midpoints Indices of shared edges requested by linear blocks.
        void reuse_midpoints(const PartDefinition &p_definition,
                             std::map<std::pair<int64_t, int64_t>, int64_t> &p_midpoints)
        {
            const auto node_count = p_definition.m_parameters.m_nodes.size(0);
            for (const auto &[name, block] : p_definition.m_elements_def)
            {
                std::span<const std::pair<int64_t, int64_t>> edges;
                std::size_t width;
                if (dynamic_cast<const C3D10Definition *>(block.get()))
                {
                    edges = tetrahedron_edges;
                    width = C3D10::m_num_nodes_per_elem;
                }
                else if (dynamic_cast<const C3D15Definition *>(block.get()))
                {
                    edges = wedge_edges;
                    width = C3D15::m_num_nodes_per_elem;
                }
                else if (dynamic_cast<const C3D20Definition *>(block.get()))
                {
                    edges = hexahedron_edges;
                    width = C3D20::m_num_nodes_per_elem;
                }
                else
                {
                    continue;
                }
                for (const auto &row : block->m_elems)
                {
                    TORCH_CHECK(row.size() == width, "Invalid quadratic connectivity in block: ", name);
                    auto index = width - edges.size();
                    for (const auto &[a, b] : edges)
                    {
                        const auto mid = row[index++];
                        const auto found = p_midpoints.find(std::minmax(row[a], row[b]));
                        if (found != p_midpoints.end())
                        {
                            TORCH_CHECK(mid >= 0 && mid < node_count &&
                                            (found->second == -1 || found->second == mid),
                                        "Invalid or conflicting midside node in block: ", name);
                            found->second = mid;
                        }
                    }
                }
            }
        }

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
                for (const auto &[name, inputs] : definition.m_elements_def)
                {
                    const auto &element = p_part.get_element(name);
                    const auto &block = element.get_definition();
                    TORCH_CHECK(block.m_element_labels.size() == block.m_elems.size(),
                                "Each solid connectivity row requires one element label.");
                    for (std::size_t row = 0; row < block.m_element_labels.size(); ++row)
                    {
                        if (!selected.contains(block.m_element_labels[row]))
                        {
                            continue;
                        }
                        const auto &surface_nodes = element.get_surface_nodes();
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

    std::shared_ptr<Part> PartDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<PartDefinition>(*this);
        }
        return std::shared_ptr<Part>(new Part(std::move(definition)));
    }

    PartRuntime::PartRuntime(const Part &p_part, const torch::Device p_device)
    {
        const auto &nodes = p_part.m_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        const auto &edges = p_part.m_midpoint_edges;
        this->m_node_sets = edges.defined() ? p_part.m_node_sets : p_part.get_definition().m_node_sets;
        const auto source = nodes.to(p_device, torch::kDouble);
        if (edges.defined() && edges.numel() > 0)
        {
            const auto endpoints = source.index_select(0, edges.to(p_device));
            this->m_nodes = torch::cat({source, endpoints.view({-1, 2, 3}).mean(1)}, 0);
        }
        else
        {
            this->m_nodes = source.clone();
        }
        this->m_device = this->m_nodes.device();
    }

    void PartRuntime::set_surface_dofs(const std::string &p_name, torch::Tensor &p_mask) const
    {
        for (const auto &surface : this->m_surfaces_runtime.at(p_name))
        {
            PartRuntime::set_node_dofs(surface->m_elems, p_mask);
        }
    }

    void PartRuntime::set_node_dofs(const std::vector<std::vector<int64_t>> &p_rows, torch::Tensor &p_mask)
    {
        TORCH_CHECK(p_mask.is_cpu() && p_mask.is_contiguous(), "Expected a contiguous CPU coordinate mask.");
        const auto count = p_mask.numel() / 3;
        auto *const active = p_mask.data_ptr<bool>();
        for (const auto &row : p_rows)
        {
            for (const auto node : row)
            {
                TORCH_CHECK(node >= 0 && node < count, "Invalid node in mesh connectivity: ", node);
                std::fill_n(active + 3 * node, 3, true);
            }
        }
    }

    std::vector<std::shared_ptr<const SurfaceRuntime>> PartRuntime::get_surfaces(const std::string &p_name) const
    {
        const auto &surfaces = this->m_surfaces_runtime.at(p_name);
        return {surfaces.begin(), surfaces.end()};
    }

    void PartRuntime::prepare_geometry()
    {
        for (const auto &[name, element] : this->m_elements_runtime)
        {
            element->prepare_geometry(this->m_nodes);
        }
        for (const auto &[name, group] : this->m_surfaces_runtime)
        {
            for (const auto &surface : group)
            {
                surface->prepare_geometry(this->m_nodes);
            }
        }
    }

    void Part::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected PartParameters.");
        if (this->m_midpoint_edges.defined())
        {
            TORCH_CHECK(parameters->m_nodes.defined() &&
                            parameters->m_nodes.sizes() == this->m_definiition->m_parameters.m_nodes.sizes(),
                        "Quadratic interpolation requires the original source node count.");
        }
        this->m_parameters = parameters->clone();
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

    void Part::bind_parent(std::weak_ptr<const Assembly> p_parent)
    {
        this->m_parent = std::move(p_parent);
        const std::weak_ptr<const Part> owner = this->weak_from_this();
        for (const auto &[name, element] : this->m_elements)
        {
            element->bind_parent(owner);
        }
        for (const auto &[name, surfaces] : this->m_surfaces)
        {
            for (const auto &surface : surfaces)
            {
                surface->bind_parent(owner);
            }
        }
    }

    Part::Part(std::shared_ptr<const PartDefinition> p_definition) : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
        if (this->m_definiition->m_order > 1)
        {
            this->_convert_linear_to_quadratic_elements();
        }
        for (const auto &[name, block] : this->m_definiition->m_elements_def)
        {
            TORCH_CHECK(block, "Missing element definition: ", name);
            if (!this->m_elements.contains(name))
            {
                auto element = block->create_component();
                TORCH_CHECK(element, "Missing element model: ", name);
                this->m_elements.emplace(name, std::move(element));
            }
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

    torch::Tensor Part::get_nodes() const
    {
        const auto &nodes = this->m_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        return this->get_parameters().m_nodes;
    }

    std::vector<std::vector<int64_t>> Part::get_surface_connectivity(const std::string &p_name) const
    {
        const auto &definition = this->get_definition();
        return surface_connectivity(*this, p_name, definition.m_surfaces.at(p_name));
    }

    std::shared_ptr<PartRuntime> Part::create_runtime(const torch::Device p_device)
    {
        const auto runtime = std::make_shared<Runtime>(*this, resolve_device(p_device));
        for (const auto &[name, element] : this->m_elements)
        {
            auto block = element->create_runtime(runtime->m_nodes, 0);
            TORCH_CHECK(block && block->get_device() == runtime->get_device(), "Invalid element runtime: ", name);
            runtime->m_elements_runtime.emplace(name, std::move(block));
        }
        for (const auto &[name, group] : this->m_surfaces)
        {
            auto &surfaces = runtime->m_surfaces_runtime[name];
            for (const auto &surface : group)
            {
                surfaces.push_back(surface->create_runtime(runtime->get_device()));
            }
        }
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return runtime;
    }

    std::shared_ptr<const PartRuntime> Part::build_runtimes(const torch::Device p_device)
    {
        const auto runtime = this->create_runtime(p_device);
        runtime->prepare_geometry();
        return runtime;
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

    void Part::_convert_linear_to_quadratic_elements()
    {
        const auto &nodes = this->m_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "Quadratic interpolation requires floating coordinates [node,3].");
        const auto node_count = nodes.size(0);
        std::map<std::pair<int64_t, int64_t>, int64_t> midpoints;
        std::map<std::string, QuadraticBlock> promoted;
        for (const auto &[name, block] : this->m_definiition->m_elements_def)
        {
            TORCH_CHECK(block, "Missing element definition: ", name);
            auto target = quadratic_block(*block);
            if (!target.m_definition)
            {
                continue;
            }
            for (const auto &row : block->m_elems)
            {
                TORCH_CHECK(row.size() == target.m_corners, "Invalid linear connectivity in block: ", name);
                for (const auto node : row)
                {
                    TORCH_CHECK(node >= 0 && node < node_count, "Invalid node index in block: ", name);
                }
                for (const auto &[a, b] : target.m_edges)
                {
                    midpoints.try_emplace(std::minmax(row[a], row[b]), -1);
                }
            }
            promoted.emplace(name, std::move(target));
        }
        if (!midpoints.empty() && promoted.size() != this->m_definiition->m_elements_def.size())
        {
            reuse_midpoints(*this->m_definiition, midpoints);
        }

        // Lexicographic edge order matches the sorted unique hashes of the Python conversion.
        std::vector<int64_t> endpoints;
        endpoints.reserve(2 * midpoints.size());
        int64_t next = node_count;
        for (auto &[edge, mid] : midpoints)
        {
            if (mid == -1)
            {
                mid = next++;
                endpoints.push_back(edge.first);
                endpoints.push_back(edge.second);
            }
        }
        for (const auto &[name, target] : promoted)
        {
            const auto &source = this->m_definiition->m_elements_def.at(name)->m_elems;
            auto &rows = target.m_definition->m_elems;
            rows.reserve(source.size());
            for (const auto &corners : source)
            {
                auto &row = rows.emplace_back();
                row.reserve(target.m_corners + target.m_edges.size());
                row.insert(row.end(), corners.begin(), corners.end());
                for (const auto &[a, b] : target.m_edges)
                {
                    row.push_back(midpoints.at(std::minmax(corners[a], corners[b])));
                }
            }
            this->m_elements.emplace(name, target.m_definition->create_component());
        }
        if (midpoints.empty())
        {
            return;
        }
        this->m_midpoint_edges = torch::tensor(endpoints, torch::kLong);
        this->m_node_sets = this->m_definiition->m_node_sets;
        for (auto &[name, members] : this->m_node_sets)
        {
            const std::unordered_set<int64_t> original(members.begin(), members.end());
            for (const auto &[edge, mid] : midpoints)
            {
                if (original.contains(edge.first) && original.contains(edge.second))
                {
                    members.push_back(mid);
                }
            }
            std::sort(members.begin(), members.end());
            members.erase(std::unique(members.begin(), members.end()), members.end());
        }
    }
} // namespace torchfea
