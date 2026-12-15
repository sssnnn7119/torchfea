#include "part/surface/surface.h"

#include "part/part.h"
#include "part/surface/surfaces.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        /// @param[in] p_part Resolved element connectivity.
        /// @param[in] p_definition Ordered block-local selections.
        /// @return Part-local node rows with the element's prescribed face winding.
        std::vector<std::vector<int64_t>> connectivity(const Part &p_part, const SurfaceDefinition &p_definition)
        {
            std::vector<std::vector<int64_t>> faces;
            for (const auto &[name, rows, face] : p_definition.m_groups)
            {
                const auto &element = p_part.get_element(name);
                const auto &block = element.get_definition().m_elems;
                const auto sides = element.get_surface_nodes();
                TORCH_CHECK(face >= 0 && static_cast<size_t>(face) < sides.size(), "Invalid face in ", name);
                for (const auto row : rows)
                {
                    TORCH_CHECK(row >= 0 && static_cast<size_t>(row) < block.size(), "Invalid local row in ", name);
                    auto &nodes = faces.emplace_back();
                    nodes.reserve(sides[face].size());
                    for (const auto node : sides[face])
                    {
                        nodes.push_back(block[row].at(node));
                    }
                }
            }
            TORCH_CHECK(p_definition.m_groups.empty() || !faces.empty(), "A surface requires at least one face.");
            return faces;
        }
    } // namespace

    void SurfaceDefinition::serialize(archive::Writer &p_out) const
    {
        p_out.integer(this->m_groups.size());
        for (const auto &[block, rows, face] : this->m_groups)
        {
            p_out.text(block);
            p_out.indices(rows);
            p_out.integer(face);
        }
    }

    std::shared_ptr<const SurfaceDefinition> SurfaceDefinition::deserialize(archive::Reader &p_in)
    {
        auto surface = std::make_shared<SurfaceDefinition>();
        for (auto n = p_in.count(); n; --n)
        {
            surface->m_groups.push_back({p_in.text(), p_in.indices(), p_in.integer()});
        }
        return surface;
    }

    std::shared_ptr<Surface> SurfaceDefinition::create_component(const Part &p_part) const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<SurfaceDefinition>(*this);
        }
        return std::shared_ptr<Surface>(new Surface(std::move(definition), p_part));
    }

    Surface::Surface(std::shared_ptr<const Definition> p_definition, const Part &p_part)
        : m_definition(std::move(p_definition))
    {
        for (const auto &face : create_surface_definitions(connectivity(p_part, *this->m_definition)))
        {
            this->m_faces.push_back(face->create_component());
        }
    }

    void Surface::bind_parent(std::weak_ptr<const Part> p_parent)
    {
        this->m_parent = std::move(p_parent);
        for (const auto &face : this->m_faces)
        {
            face->bind_parent(this->weak_from_this());
        }
    }

    std::vector<std::vector<int64_t>> Surface::get_connectivity() const
    {
        const auto part = this->m_parent.lock();
        TORCH_CHECK(part, "The owning part is unavailable.");
        return connectivity(*part, *this->m_definition);
    }

    torch::Tensor Surface::get_triangle_mesh() const
    {
        std::vector<int64_t> indices;
        for (const auto &group : this->m_faces)
        {
            const auto &faces = group->get_definition().m_elems;
            const auto triangles = group->get_triangles();
            indices.reserve(indices.size() + faces.size() * triangles.size() * 3);
            for (const auto &triangle : triangles)
            {
                for (const auto &face : faces)
                {
                    for (const auto index : triangle)
                    {
                        indices.push_back(face[index]);
                    }
                }
            }
        }
        return torch::tensor(indices, torch::kLong).view({-1, 3}).to(this->m_device);
    }

    void Surface::prepare()
    {
        for (const auto &face : this->m_faces)
        {
            face->prepare();
        }
    }

    std::shared_ptr<Surface> Surface::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<Surface>(new Surface());
        copy->m_device = p_device;
        copy->m_definition = this->m_definition;
        for (const auto &face : this->m_faces)
        {
            copy->m_faces.push_back(face->shallow_copy(p_device));
        }

        return copy;
    }
} // namespace torchfea
