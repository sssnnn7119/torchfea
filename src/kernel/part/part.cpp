#include "part/part.h"

#include "serialization/archive.h"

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
        /// Preserves existing midside nodes where linear and quadratic blocks meet.
        ///
        /// @param[in] p_definition Source blocks and original node coordinates.
        /// @param[in,out] p_midpoints Indices of shared edges requested by linear blocks.
        void reuse_midpoints(const PartDefinition &p_definition,
                             std::map<std::pair<int64_t, int64_t>, int64_t> &p_midpoints)
        {
            const auto node_count = p_definition.m_parameters.get_node_count();
            for (const auto &[name, block] : p_definition.get_elements())
            {
                const auto [corners, edges] = block->get_midside_nodes();
                if (edges.empty())
                {
                    continue;
                }
                for (const auto &row : block->m_elems)
                {
                    TORCH_CHECK(row.size() == corners + edges.size(),
                                "Invalid quadratic connectivity in block: ", name);
                    auto index = corners;
                    for (const auto &[a, b] : edges)
                    {
                        const auto mid = row[index++];
                        const auto found = p_midpoints.find(std::minmax(row[a], row[b]));
                        if (found != p_midpoints.end())
                        {
                            TORCH_CHECK(mid >= 0 && mid < node_count && (found->second == -1 || found->second == mid),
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
        p_out.named(this->m_elements_def);
        p_out.named_indices(this->m_node_sets);
        p_out.named(this->m_surfaces_def);
    }

    std::shared_ptr<const PartDefinition> PartDefinition::deserialize(archive::Reader &p_in)
    {
        const auto nodes = p_in.tensor();
        const auto order = p_in.integer();
        TORCH_CHECK(order >= 0 && order <= UINT8_MAX, "Invalid part order.");
        auto part = std::make_shared<PartDefinition>(PartParameters(nodes), static_cast<uint8_t>(order));
        if (!p_in.named(part->m_elements_def))
        {
            return {};
        }
        p_in.named_indices(part->m_node_sets);
        return p_in.named(part->m_surfaces_def) ? part : nullptr;
    }

    std::shared_ptr<const PartDefinition> PartDefinition::clone() const
    {
        auto copy = std::make_shared<PartDefinition>(_copy_parameters(this->m_parameters), this->m_order);
        copy->m_node_sets = this->m_node_sets;
        copy->m_elements_def = this->m_elements_def;
        copy->m_surfaces_def = this->m_surfaces_def;
        _clone_children(copy->m_elements_def);
        _clone_children(copy->m_surfaces_def);
        return copy;
    }

    std::shared_ptr<Part> PartDefinition::_create_component() const
    {
        auto part = std::shared_ptr<Part>(new Part(this->shared_from_this()));
        part->_bind_children();
        return part;
    }

    void Part::set_required_DoFs(std::span<uint8_t> p_mask) const
    {
        for (const auto &[name, element] : this->m_elements)
        {
            element->set_required_DoFs(p_mask);
        }
    }

    void Part::set_surface_dofs(const std::string &p_name, std::span<uint8_t> p_mask) const
    {
        for (const auto &surface : this->m_surfaces.at(p_name)->m_faces)
        {
            Part::set_node_dofs(surface->get_definition().m_elems, p_mask);
        }
    }

    void Part::set_node_dofs(const std::vector<std::vector<int64_t>> &p_rows, std::span<uint8_t> p_mask)
    {
        const auto count = static_cast<int64_t>(p_mask.size() / 3);
        for (const auto &row : p_rows)
        {
            for (const auto node : row)
            {
                TORCH_CHECK(node >= 0 && node < count, "Invalid node in mesh connectivity: ", node);
                std::fill_n(p_mask.begin() + 3 * node, 3, 1);
            }
        }
    }

    std::vector<std::shared_ptr<const BaseSurface>> Part::get_surfaces(const std::string &p_name) const
    {
        const auto &surfaces = this->m_surfaces.at(p_name)->m_faces;
        return {surfaces.begin(), surfaces.end()};
    }

    void Part::prepare()
    {
        this->m_nodes = this->get_reference_nodes();

        for (const auto &[name, element] : this->m_elements)
        {
            element->prepare();
        }
        for (const auto &[name, surface] : this->m_surfaces)
        {
            surface->prepare();
        }
    }

    void Part::_bind_children()
    {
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

    Part::Part(std::shared_ptr<const PartDefinition> p_definition) : m_definition(std::move(p_definition))
    {
        this->m_definition->m_parameters.validate();
        if (this->m_definition->m_order > 1)
        {
            this->_convert_linear_to_quadratic_elements();
        }
        for (const auto &[name, block] : this->m_definition->get_elements())
        {
            if (!this->m_elements.contains(name))
            {
                auto element = block->_create_component();
                TORCH_CHECK(element, "Missing element model: ", name);
                this->m_elements.emplace(name, std::move(element));
            }
        }
        const auto boundary = std::make_shared<SurfaceDefinition>(exterior(this->m_elements));
        this->m_surfaces.emplace(m_exterior_name, boundary->_create_component(*this));
        for (const auto &[name, selection] : this->m_definition->get_surfaces())
        {
            TORCH_CHECK(name != m_exterior_name, "Surface name part_extern is reserved for the part exterior.");
            TORCH_CHECK(!selection->m_groups.empty(), "A surface requires at least one face.");
            this->m_surfaces.emplace(name, selection->_create_component(*this));
        }
    }

    void PartParameters::validate() const
    {
        const auto &nodes = this->m_nodes;
        TORCH_CHECK(nodes.defined() && nodes.is_floating_point() && nodes.dim() == 2 && nodes.size(1) == 3,
                    "PartParameters requires floating reference coordinates [node,3].");
    }

    torch::Tensor Part::get_reference_nodes() const
    {
        const auto &nodes = this->m_definition->m_parameters.m_nodes;
        if (this->m_midpoint_edges->empty())
        {
            return nodes.scalar_type() == torch::kDouble ? nodes.clone() : nodes.to(torch::kDouble);
        }
        const auto source = nodes.to(torch::kDouble);
        const auto endpoints = source.index_select(0, torch::tensor(*this->m_midpoint_edges, torch::kLong));
        return torch::cat({source, endpoints.view({-1, 2, 3}).mean(1)}, 0);
    }

    void Part::_convert_linear_to_quadratic_elements()
    {
        const auto node_count = this->m_definition->m_parameters.get_node_count();
        std::map<std::pair<int64_t, int64_t>, int64_t> midpoints;
        std::map<std::string, std::shared_ptr<ElementDefinition>> promoted;
        for (const auto &[name, block] : this->m_definition->get_elements())
        {
            auto target = block->create_quadratic();
            if (!target)
            {
                continue;
            }
            const auto [corner_count, edges] = target->get_midside_nodes();
            for (const auto &row : block->m_elems)
            {
                TORCH_CHECK(row.size() == corner_count, "Invalid linear connectivity in block: ", name);
                for (const auto node : row)
                {
                    TORCH_CHECK(node >= 0 && node < node_count, "Invalid node index in block: ", name);
                }
                for (const auto &[a, b] : edges)
                {
                    midpoints.try_emplace(std::minmax(row[a], row[b]), -1);
                }
            }
            promoted.emplace(name, std::move(target));
        }
        if (!midpoints.empty() && promoted.size() != this->m_definition->get_elements().size())
        {
            reuse_midpoints(*this->m_definition, midpoints);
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
            const auto &source = this->m_definition->get_elements().at(name)->m_elems;
            const auto [corner_count, edges] = target->get_midside_nodes();
            auto &rows = target->m_elems;
            rows.reserve(source.size());
            for (const auto &corners : source)
            {
                auto &row = rows.emplace_back();
                row.reserve(corner_count + edges.size());
                row.insert(row.end(), corners.begin(), corners.end());
                for (const auto &[a, b] : edges)
                {
                    row.push_back(midpoints.at(std::minmax(corners[a], corners[b])));
                }
            }
            this->m_elements.emplace(name, target->_create_component());
        }
        if (midpoints.empty())
        {
            return;
        }
        this->m_midpoint_edges = std::make_shared<const std::vector<int64_t>>(std::move(endpoints));
        auto expanded = this->m_definition->get_node_sets();
        for (auto &[name, members] : expanded)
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
        this->m_node_sets = std::make_shared<const std::map<std::string, std::vector<int64_t>>>(std::move(expanded));
    }

    std::shared_ptr<Part> Part::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Part>(new Part());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        if (this->m_nodes.defined())
        {
            copy->m_nodes = this->m_nodes.to(p_device);
        }
        copy->m_midpoint_edges = this->m_midpoint_edges;
        copy->m_node_sets = this->m_node_sets;
        for (const auto &[name, element] : this->m_elements)
        {
            copy->m_elements.emplace(name, element->shallow_copy(p_device));
        }
        for (const auto &[name, surface] : this->m_surfaces)
        {
            copy->m_surfaces.emplace(name, surface->shallow_copy(p_device));
        }

        copy->_bind_children();
        return copy;
    }
} // namespace torchfea
