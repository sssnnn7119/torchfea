#include "part/surface/surface.h"

#include "part/surface/surfaces.h"
#include "part/part.h"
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

        /// Preserves the winding and triangle ordering of the original surface interpolation.
        /// @param[in] p_faces Uniform T3, T6, Q4 or Q8 connectivity.
        /// @param[in,out] p_indices Flattened part-local triangle rows.
        void triangulate(const std::vector<std::vector<int64_t>> &p_faces, std::vector<int64_t> &p_indices)
        {
            if (p_faces.empty())
            {
                return;
            }
            static constexpr std::array<int, 3> t3[]{{0, 1, 2}};
            static constexpr std::array<int, 3> q4[]{{0, 1, 2}, {0, 2, 3}};
            static constexpr std::array<int, 3> t6[]{{0, 3, 5}, {1, 4, 3}, {2, 5, 4}, {3, 4, 5}};
            static constexpr std::array<int, 3> q8[]{{0, 4, 7}, {1, 5, 4}, {2, 6, 5},
                                                     {3, 7, 6}, {7, 4, 5}, {7, 5, 6}};
            std::span<const std::array<int, 3>> triangles;
            switch (p_faces.front().size())
            {
            case 3: triangles = t3; break;
            case 4: triangles = q4; break;
            case 6: triangles = t6; break;
            case 8: triangles = q8; break;
            default: TORCH_CHECK(false, "Unsupported surface interpolation.");
            }
            p_indices.reserve(p_indices.size() + p_faces.size() * triangles.size() * 3);
            for (const auto &triangle : triangles)
            {
                for (const auto &face : p_faces)
                {
                    for (const auto index : triangle)
                    {
                        p_indices.push_back(face[index]);
                    }
                }
            }
        }

    }  // namespace

    std::vector<std::vector<int64_t>> Part::get_surface_connectivity(const std::string &p_name) const
    {
        return connectivity(*this, this->get_surface(p_name).get_definition());
    }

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
        : m_definiition(std::move(p_definition)), m_parameters(this->m_definiition->m_parameters)
    {
        for (const auto &face : create_surface_definitions(connectivity(p_part, *this->m_definiition)))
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

    void Surface::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected SurfaceParameters.");
        this->m_parameters = *parameters;
    }

    std::vector<std::vector<int64_t>> Surface::get_connectivity() const
    {
        const auto part = this->m_parent.lock();
        TORCH_CHECK(part, "The owning part is unavailable.");
        return connectivity(*part, *this->m_definiition);
    }

    torch::Tensor Surface::get_triangle_mesh() const
    {
        std::vector<int64_t> indices;
        for (const auto &face : this->m_faces)
        {
            triangulate(face->get_definition().m_elems, indices);
        }
        return torch::tensor(indices, torch::kLong).view({-1, 3});
    }

    torch::Tensor SurfaceRuntime::get_triangle_mesh() const
    {
        std::vector<int64_t> indices;
        for (const auto &face : this->m_faces_runtime)
        {
            triangulate(face->m_elems, indices);
        }
        return torch::tensor(indices, torch::kLong).view({-1, 3}).to(this->m_device);
    }

    SurfaceRuntime &Surface::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const SurfaceRuntime &Surface::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    std::shared_ptr<SurfaceRuntime> Surface::create_runtime(const torch::Tensor &p_nodes)
    {
        auto runtime = std::make_shared<Runtime>();
        runtime->m_device = p_nodes.device();
        for (const auto &face : this->m_faces)
        {
            runtime->m_faces_runtime.push_back(face->create_runtime(p_nodes));
        }
        this->m_runtimes.insert_or_assign(p_nodes.device(), runtime);
        return runtime;
    }

    void SurfaceRuntime::initialize()
    {
        for (const auto &face : this->m_faces_runtime)
        {
            face->initialize();
        }
    }

    void Surface::clear_runtimes()
    {
        this->m_runtimes.clear();
        for (const auto &face : this->m_faces)
        {
            face->clear_runtimes();
        }
    }
}  // namespace torchfea
