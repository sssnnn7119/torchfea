#include "part/part.h"

#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "serialization/definition.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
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
            std::shared_ptr<Element3DDefinition> m_definition; ///< New topology with the original row order and materials.
            std::span<const std::pair<int64_t, int64_t>> m_edges; ///< Local endpoints in midside-node order.
            std::size_t m_corners; ///< Expected number of linear nodes.
        };

        /// @param[in] p_block Original element definition.
        /// @return Empty quadratic connectivity for a linear solid, or no target for other blocks.
        QuadraticBlock quadratic_block(const ElementDefinition &p_block)
        {
            std::vector<std::vector<int64_t>> rows;
            if (dynamic_cast<const C3D4Definition *>(&p_block))
            {
                return {std::make_shared<C3D10Definition>(std::move(rows)),
                        tetrahedron_edges, C3D4::m_num_nodes_per_elem};
            }
            if (dynamic_cast<const C3D6Definition *>(&p_block))
            {
                return {std::make_shared<C3D15Definition>(std::move(rows)),
                        wedge_edges, C3D6::m_num_nodes_per_elem};
            }
            if (dynamic_cast<const C3D8Definition *>(&p_block))
            {
                return {std::make_shared<C3D20Definition>(std::move(rows)),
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
            for (const auto &[name, block] : p_definition.get_elements())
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

        /// Counts faces across every block, ignoring winding but retaining all midside nodes.
        /// @param[in] p_elements Working element blocks after any quadratic promotion.
        /// @return Exterior rows grouped by block and local face, in deterministic order.
        SurfaceDefinition exterior(const std::map<std::string, std::shared_ptr<BaseElement>> &p_elements)
        {
            struct FaceHash
            {
                std::size_t operator()(const std::array<int64_t, 8> &p_nodes) const noexcept
                {
                    std::size_t hash = 0;
                    for (const auto node : p_nodes)
                    {
                        hash ^= std::hash<int64_t>{}(node) + 0x9e3779b9U + (hash << 6) + (hash >> 2);
                    }
                    return hash;
                }
            };

            std::unordered_map<std::array<int64_t, 8>, std::size_t, FaceHash> first;
            std::vector<bool> unique;
            for (const auto &[name, element] : p_elements)
            {
                const auto &rows = element->get_definition().m_elems;
                for (const auto side : element->get_surface_nodes())
                {
                    TORCH_CHECK(side.size() <= 8, "Unsupported face width in ", name);
                    for (const auto &row : rows)
                    {
                        std::array<int64_t, 8> key;
                        key.fill(-1);
                        for (std::size_t i = 0; i < side.size(); ++i)
                        {
                            TORCH_CHECK(static_cast<std::size_t>(side[i]) < row.size() && row[side[i]] >= 0,
                                        "Invalid face connectivity in ", name);
                            key[i] = row[side[i]];
                        }
                        std::sort(key.begin(), key.begin() + side.size());
                        const auto [it, inserted] = first.try_emplace(key, unique.size());
                        unique.push_back(inserted);
                        if (!inserted)
                        {
                            unique[it->second] = false;
                        }
                    }
                }
            }

            SurfaceDefinition result;
            std::size_t index = 0;
            for (const auto &[name, element] : p_elements)
            {
                const auto count = element->get_definition().m_elems.size();
                const auto sides = element->get_surface_nodes();
                for (std::size_t face = 0; face < sides.size(); ++face)
                {
                    std::vector<int64_t> rows;
                    for (std::size_t row = 0; row < count; ++row)
                    {
                        if (unique[index++])
                        {
                            rows.push_back(static_cast<int64_t>(row));
                        }
                    }
                    if (!rows.empty())
                    {
                        result.m_groups.push_back({name, std::move(rows), static_cast<int64_t>(face)});
                    }
                }
            }
            return result;
        }

    } // namespace

    void PartDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.tensor(this->m_parameters.m_nodes);
        p_out.integer(this->m_order);
        const auto &elements = archive::registry().m_elements;
        p_out.named(this->m_elements_def, [&](const auto &p_block) { elements.write(p_out, *p_block); });
        p_out.named(this->m_node_sets, [&](const auto &p_rows) { p_out.indices(p_rows); });
        p_out.named(this->m_surfaces_def, [&](const auto &p_surface) { p_surface->serialize(p_out); });
    }

    std::shared_ptr<const PartDefinition> PartDefinition::deserialize(archive::Reader &p_in)
    {
        const auto nodes = p_in.tensor();
        const auto order = p_in.integer();
        TORCH_CHECK(order >= 0 && order <= UINT8_MAX, "Invalid part order.");
        auto part = std::make_shared<PartDefinition>(PartParameters(nodes), static_cast<uint8_t>(order));
        p_in.named(part->m_elements_def, [&] { return archive::registry().m_elements.read(p_in); });
        p_in.named(part->m_node_sets, [&] { return p_in.indices(); });
        p_in.named(part->m_surfaces_def, [&] { return SurfaceDefinition::deserialize(p_in); });
        return part;
    }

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
        std::tie(this->m_nodes, this->m_node_sets) = p_part.get_reference_mesh(p_device);
        this->m_device = p_device;
    }

    void PartRuntime::set_surface_dofs(const std::string &p_name, torch::Tensor &p_mask) const
    {
        for (const auto &surface : this->m_surfaces_runtime.at(p_name)->m_faces_runtime)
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

    std::vector<std::shared_ptr<const BaseSurfaceRuntime>> PartRuntime::get_surfaces(const std::string &p_name) const
    {
        const auto &surfaces = this->m_surfaces_runtime.at(p_name)->m_faces_runtime;
        return {surfaces.begin(), surfaces.end()};
    }

    void PartRuntime::initialize()
    {
        for (const auto &[name, element] : this->m_elements_runtime)
        {
            element->initialize();
        }
        for (const auto &[name, surface] : this->m_surfaces_runtime)
        {
            surface->initialize();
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

    PartRuntime &Part::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const PartRuntime &Part::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<const PartRuntime> Part::get_shared_runtime(const torch::Device p_device) const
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
        for (const auto &[name, surface] : this->m_surfaces)
        {
            surface->bind_parent(owner);
        }
    }

    Part::Part(std::shared_ptr<const PartDefinition> p_definition) : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
        if (this->m_definiition->m_order > 1)
        {
            this->_convert_linear_to_quadratic_elements();
        }
        for (const auto &[name, block] : this->m_definiition->get_elements())
        {
            TORCH_CHECK(block, "Missing element definition: ", name);
            if (!this->m_elements.contains(name))
            {
                auto element = block->create_component();
                TORCH_CHECK(element, "Missing element model: ", name);
                this->m_elements.emplace(name, std::move(element));
            }
        }
        const auto boundary = std::make_shared<SurfaceDefinition>(exterior(this->m_elements));
        this->m_surfaces.emplace(m_exterior_name, boundary->create_component(*this));
        for (const auto &[name, selection] : this->m_definiition->get_surfaces())
        {
            TORCH_CHECK(selection, "Missing surface definition: ", name);
            TORCH_CHECK(name != m_exterior_name, "Surface name part_extern is reserved for the part exterior.");
            TORCH_CHECK(!selection->m_groups.empty(), "A surface requires at least one face.");
            this->m_surfaces.emplace(name, selection->create_component(*this));
        }
    }

    std::pair<torch::Tensor, std::map<std::string, std::vector<int64_t>>>
    Part::get_reference_mesh(const torch::Device p_device) const
    {
        const auto &nodes = this->m_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        const auto &edges = this->m_midpoint_edges;
        const auto &sets = edges.defined() ? this->m_node_sets : this->get_definition().get_node_sets();
        const auto source = nodes.to(p_device, torch::kDouble);
        if (edges.defined() && edges.numel() > 0)
        {
            const auto endpoints = source.index_select(0, edges.to(p_device));
            return {torch::cat({source, endpoints.view({-1, 2, 3}).mean(1)}, 0), sets};
        }
        return {source.clone(), sets};
    }

    torch::Tensor Part::get_nodes() const
    {
        const auto &nodes = this->m_parameters.m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
        return this->get_parameters().m_nodes;
    }

    std::shared_ptr<PartRuntime> Part::create_runtime(const torch::Device p_device)
    {
        const auto runtime = std::shared_ptr<Runtime>(new Runtime(*this, p_device));
        for (const auto &[name, element] : this->m_elements)
        {
            auto block = element->create_runtime(runtime->m_nodes);
            TORCH_CHECK(block && block->get_device() == runtime->get_device(), "Invalid element runtime: ", name);
            runtime->m_elements_runtime.emplace(name, std::move(block));
        }
        for (const auto &[name, surface] : this->m_surfaces)
        {
            runtime->m_surfaces_runtime.emplace(name, surface->create_runtime(runtime->m_nodes));
        }
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return runtime;
    }

    void Part::clear_runtimes()
    {
        this->m_runtimes.clear();
        for (const auto &[name, element] : this->m_elements)
        {
            element->clear_runtimes();
        }
        for (const auto &[name, surface] : this->m_surfaces)
        {
            surface->clear_runtimes();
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
        for (const auto &[name, block] : this->m_definiition->get_elements())
        {
            TORCH_CHECK(block, "Missing element definition: ", name);
            auto target = quadratic_block(*block);
            if (!target.m_definition)
            {
                continue;
            }
            target.m_definition->m_energies_def = static_cast<const Element3DDefinition &>(*block).get_energies();
            target.m_definition->m_materials_def = block->m_materials_def;
            target.m_definition->m_material_element_indices = block->m_material_element_indices;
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
        if (!midpoints.empty() && promoted.size() != this->m_definiition->get_elements().size())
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
            const auto &source = this->m_definiition->get_elements().at(name)->m_elems;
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
        this->m_node_sets = this->m_definiition->get_node_sets();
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
