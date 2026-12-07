#include "model/boundarys/boundary_condition.h"
#include "model/assembly.h"

namespace torchfea
{
    Boundary_Condition::Boundary_Condition(std::string instance_name, std::string set_nodes_name,
                                          std::vector<int64_t> indexDoF)
        : BaseBoundary(std::move(indexDoF), 3), instance_name(std::move(instance_name)),
          set_nodes_name(std::move(set_nodes_name))
    {
    }

    void Boundary_Condition::initialize(const Assembly &assembly)
    {
        BaseObj::initialize(assembly);
        const auto instance = assembly.registry("instance")->get(instance_name);
        const auto part = assembly.registry("part")->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
        index_nodes = part->index_set(&MeshSetsMembers::m_set_nodes, set_nodes_name);
        _constraint_index = instance->read(ObjectMembers::_RGC_index).toInt();
    }

    void Boundary_Condition::apply(const Assembly &assembly, std::vector<int> &p_nodes,
                                   std::vector<int> &) const
    {
        const int mask = component_mask();
        for (int node : assembly.require_node_set(instance_name, set_nodes_name))
            p_nodes.at(node) |= mask;
    }

    std::map<std::string, c10::IValue> Boundary_Condition::_serialize() const
    {
        auto fields = BaseBoundary::_serialize();
        fields.emplace("instance_name", instance_name);
        fields.emplace("set_nodes_name", set_nodes_name);
        return fields;
    }
} // namespace torchfea
