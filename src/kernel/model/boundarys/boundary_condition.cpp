#include "model/boundarys/boundary_condition.h"
#include "model/assembly.h"

namespace torchfea
{
    Boundary_Condition::Boundary_Condition(std::string p_instance_name, std::string p_set_nodes_name,
                                          std::vector<int64_t> p_indexDoF)
        : BaseBoundary(std::move(p_indexDoF), 3), m_instance_name(std::move(p_instance_name)),
          m_set_nodes_name(std::move(p_set_nodes_name))
    {
    }

    void Boundary_Condition::initialize(const Assembly &p_assembly)
    {
        if (p_assembly.get_instances()->contains(this->m_instance_name))
        {
            if (this->m_RGC_index)
                this->BaseObj::initialize(p_assembly);
            const auto instance = p_assembly.get_instances()->get(this->m_instance_name);
            const auto part = p_assembly.get_parts()->get(instance->get_field(&InstanceMembers::m_part_name).value());
            this->m_index_nodes = part->index_set(&MeshSetsMembers::m_set_nodes, this->m_set_nodes_name);
            this->m_constraint_index = instance->get_object_field(ObjectMembers::m_RGC_index).value();
        }
        else
        {
            this->m_constraint_index = p_assembly.instance_RGC_index(this->m_instance_name);
            this->m_index_nodes = at::tensor(p_assembly.require_node_set(this->m_instance_name, this->m_set_nodes_name), at::kLong)
                                 - p_assembly.index_start(this->m_constraint_index) / 3;
        }
    }

    void Boundary_Condition::apply(const Assembly &p_assembly, std::vector<int> &p_nodes,
                                   std::vector<int> &) const
    {
        const int mask = this->component_mask();
        for (int node : p_assembly.require_node_set(this->m_instance_name, this->m_set_nodes_name))
            p_nodes.at(node) |= mask;
    }

    Serializable::Fields Boundary_Condition::_serialize() const
    {
        auto fields = this->BaseBoundary::_serialize();
        fields.emplace("instance_name", this->m_instance_name);
        fields.emplace("set_nodes_name", this->m_set_nodes_name);
        return fields;
    }
} // namespace torchfea
