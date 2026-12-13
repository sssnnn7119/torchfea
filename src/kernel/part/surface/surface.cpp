#include "part/surface/surface.h"

#include "part/surface/surfaces.h"
#include "part/part.h"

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
            TORCH_CHECK(!faces.empty(), "A surface requires at least one face.");
            return faces;
        }

    }  // namespace

    std::vector<std::vector<int64_t>> Part::get_surface_connectivity(const std::string &p_name) const
    {
        return connectivity(*this, *this->get_definition().get_surfaces().at(p_name));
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
