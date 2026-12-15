#include "assembly/boundarys/boundary_condition.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        const bool registered = BoundaryDefinition::register_type<
            BoundaryConditionDefinition>(); ///< Registers the BoundaryCondition definition.
    } // namespace

    void BoundaryConditionDefinition::write_fields(archive::Writer &p_out) const
    {
        p_out.text(this->m_instance_name);
        p_out.text(this->m_node_set_name);
        p_out.indices(this->m_components);
    }

    std::shared_ptr<const BoundaryDefinition> BoundaryConditionDefinition::read_fields(archive::Reader &p_in)
    {
        const auto instance_name = p_in.text();
        const auto node_set_name = p_in.text();
        const auto components = p_in.indices();
        return std::make_shared<BoundaryConditionDefinition>(instance_name, node_set_name, components);
    }

    std::shared_ptr<BaseBoundary> BoundaryConditionDefinition::_create_component() const
    {
        return std::shared_ptr<BoundaryCondition>(new BoundaryCondition(this->shared_from_this()));
    }

    void BoundaryCondition::build_dofs()
    {
        const auto assembly = this->get_parent().lock();
        TORCH_CHECK(assembly, "Component has no assembly.");
        const auto &def = this->get_definition();
        const auto &instance = assembly->get_instance(def.m_instance_name);
        const auto &set = instance.get_part().get_node_set(def.m_node_set_name);
        const auto [start, end] = instance.get_rgc_slice();
        for (const auto component : def.m_components)
        {
            TORCH_CHECK(component >= 0 && component < 3, "Invalid boundary component.");
        }
        this->m_output_dofs.clear();
        this->m_output_dofs.reserve(set.size() * def.m_components.size());
        for (const auto node : set)
        {
            TORCH_CHECK(node >= 0 && node < (end - start) / 3, "Invalid boundary node set.");
            for (const auto component : def.m_components)
            {
                this->m_output_dofs.push_back(start + 3 * node + component);
            }
        }
    }

    std::shared_ptr<BaseBoundary> BoundaryCondition::shallow_copy(torch::Device p_device) const
    {
        auto copy = std::shared_ptr<BoundaryCondition>(new BoundaryCondition(this->m_definition));
        copy->m_device = p_device;
        copy->m_rgc_slice = this->m_rgc_slice;
        copy->m_output_dofs = this->m_output_dofs;
        return copy;
    }
} // namespace torchfea
