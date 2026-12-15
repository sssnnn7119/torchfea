#include "common.h"

#include "assembly/boundarys/boundary_condition_rp.h"
#include "assembly/constraints/couple.h"

#include <tuple>

struct torchfea_handle_system
{
    torchfea::System m_value;
};

using namespace torchfea::detail;

namespace
{
    /// @param[out] p_out_start First RGC index, zero on failure.
    /// @param[out] p_out_end Exclusive RGC end, zero on failure.
    /// @param[in] p_action Retrieves the requested coordinate range.
    /// @return Status of the checked slice lookup.
    template <class F> torchfea_status output_slice(int64_t *p_out_start, int64_t *p_out_end, F &&p_action) noexcept
    {
        return invoke_api(
            [&]
            {
                if (p_out_start)
                {
                    *p_out_start = 0;
                }
                if (p_out_end)
                {
                    *p_out_end = 0;
                }
                require(p_out_start && p_out_end && p_out_start != p_out_end, "Expected two distinct output slots.");
                std::tie(*p_out_start, *p_out_end) = p_action();
            });
    }

    /// Borrows a model whose geometry is ready for direct evaluation.
    /// @param[in] p_view Assembly handle owned by a controller or an analysis callback.
    /// @return Prepared assembly for the duration of the call.
    const torchfea::Assembly &prepared_assembly(const torchfea_handle_assembly *p_view)
    {
        const auto &model = borrow<const torchfea::Assembly>(p_view);
        require(model.is_prepared(), "Call Assembly_prepare before numerical evaluation.");
        return model;
    }

    /// Checks the node selection shared by placement and RGC queries.
    /// @param[in] p_instance Placement defining the admissible node range.
    /// @param[in] p_indices Part-local rows in caller order.
    void check_instance_node_indices(const torchfea::Instance &p_instance, const torch::Tensor &p_indices)
    {
        require(p_indices.layout() == torch::kStrided && p_indices.dim() == 1 &&
                    p_indices.scalar_type() == torch::kLong,
                "Expected a flat int64 node selection.");
        const auto count = p_instance.get_part().get_node_count();
        if (((p_indices < 0) | (p_indices >= count)).any().item<bool>())
        {
            throw std::out_of_range("Node index outside the instance.");
        }
    }
} // namespace

extern "C"
{
torchfea_status torchfea_create_InstanceDefinition(const char *p_part_name, const torchfea_handle_tensor *p_translation,
                                                   const torchfea_handle_tensor *p_rotation,
                                                   torchfea_handle_instance_definition **p_out_instance)
{
    return output(
        p_out_instance,
        [&]
        {
            return new torchfea_handle_instance_definition{std::make_shared<torchfea::InstanceDefinition>(
                name(p_part_name), torchfea::InstanceParameters(p_translation ? tensor(p_translation) : torch::Tensor{},
                                                                p_rotation ? tensor(p_rotation) : torch::Tensor{}))};
        });
}

torchfea_status torchfea_function_InstanceDefinition_get_part_name(
    const torchfea_handle_instance_definition *p_instance, const char **p_out_name)
{
    return output(p_out_name, [&] { return required(p_instance).m_value->m_part_name.c_str(); });
}

torchfea_status torchfea_function_InstanceDefinition_get_translation(
    const torchfea_handle_instance_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::InstanceDefinition>(p_definition);
                      return !value.m_parameters.m_translation.defined()
                                 ? nullptr
                                 : owned(value.m_parameters.m_translation.clone());
                  });
}

torchfea_status torchfea_function_InstanceDefinition_get_rotation(
    const torchfea_handle_instance_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::InstanceDefinition>(p_definition);
                      return !value.m_parameters.m_rotation.defined() ? nullptr
                                                                      : owned(value.m_parameters.m_rotation.clone());
                  });
}

void torchfea_destroy_InstanceDefinition(torchfea_handle_instance_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_ReferencePointDefinition(const torchfea_handle_tensor *p_node,
                                                         torchfea_handle_reference_point_definition **p_out_point)
{
    return output(p_out_point,
                  [&]
                  {
                      return new torchfea_handle_reference_point_definition{
                          std::make_shared<torchfea::ReferencePointDefinition>(
                              torchfea::ReferencePointParameters(tensor(p_node)))};
                  });
}

torchfea_status torchfea_function_ReferencePointDefinition_get_node(
    const torchfea_handle_reference_point_definition *p_point, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_point).m_value->m_parameters.m_node.clone()); });
}

void torchfea_destroy_ReferencePointDefinition(torchfea_handle_reference_point_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_BoundaryConditionDefinition(const char *p_instance_name, const char *p_node_set_name,
                                                            const int64_t *p_components, const size_t p_count,
                                                            torchfea_handle_boundary_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_boundary_definition{
                          std::make_shared<torchfea::BoundaryConditionDefinition>(
                              name(p_instance_name), name(p_node_set_name), indices(p_components, p_count))};
                  });
}

torchfea_status torchfea_create_BoundaryConditionRpDefinition(const char *p_rp_name, const int64_t *p_components,
                                                              const size_t p_count,
                                                              torchfea_handle_boundary_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_boundary_definition{
                          std::make_shared<torchfea::BoundaryConditionRpDefinition>(name(p_rp_name),
                                                                                    indices(p_components, p_count))};
                  });
}

torchfea_status torchfea_function_BoundaryDefinition_get_type(const torchfea_handle_boundary_definition *p_definition,
                                                              const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

torchfea_status torchfea_function_BoundaryConditionDefinition_get_instance_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value, [&]
                  { return read_record<torchfea::BoundaryConditionDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_BoundaryConditionDefinition_get_node_set_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value, [&]
                  { return read_record<torchfea::BoundaryConditionDefinition>(p_definition).m_node_set_name.c_str(); });
}

torchfea_status torchfea_function_BoundaryConditionDefinition_get_components(
    const torchfea_handle_boundary_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::BoundaryConditionDefinition>(p_definition);
                      return owned(torch::tensor(value.m_components, torch::kLong));
                  });
}

torchfea_status torchfea_function_BoundaryConditionRpDefinition_get_rp_name(
    const torchfea_handle_boundary_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::BoundaryConditionRpDefinition>(p_definition).m_rp_name.c_str(); });
}

torchfea_status torchfea_function_BoundaryConditionRpDefinition_get_components(
    const torchfea_handle_boundary_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &value = read_record<torchfea::BoundaryConditionRpDefinition>(p_definition);
                      return owned(torch::tensor(value.m_components, torch::kLong));
                  });
}

void torchfea_destroy_BoundaryDefinition(torchfea_handle_boundary_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_CoupleDefinition(const char *p_instance_name, const char *p_node_set_name,
                                                 const char *p_rp_name,
                                                 torchfea_handle_constraint_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return new torchfea_handle_constraint_definition{std::make_shared<torchfea::CoupleDefinition>(
                          name(p_instance_name), name(p_node_set_name), name(p_rp_name))};
                  });
}

torchfea_status torchfea_function_CoupleDefinition_get_instance_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::CoupleDefinition>(p_definition).m_instance_name.c_str(); });
}

torchfea_status torchfea_function_CoupleDefinition_get_node_set_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value,
                  [&] { return read_record<torchfea::CoupleDefinition>(p_definition).m_node_set_name.c_str(); });
}

torchfea_status torchfea_function_CoupleDefinition_get_rp_name(
    const torchfea_handle_constraint_definition *p_definition, const char **p_out_value)
{
    return output(p_out_value, [&] { return read_record<torchfea::CoupleDefinition>(p_definition).m_rp_name.c_str(); });
}

void torchfea_destroy_ConstraintDefinition(torchfea_handle_constraint_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_create_AssemblyDefinition(torchfea_handle_assembly_definition **p_out_definition)
{
    return output(
        p_out_definition,
        [&] { return reinterpret_cast<torchfea_handle_assembly_definition *>(new torchfea::AssemblyDefinition()); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_load_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_loads().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_load_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      const auto &loads = borrow<const torchfea::AssemblyDefinition>(p_definition).get_loads();
                      return entry_name(loads, p_index);
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_assign(torchfea_handle_assembly_definition *p_definition,
                                                            const torchfea_handle_assembly_definition *p_source)
{
    return invoke_api(
        [&]
        { borrow<torchfea::AssemblyDefinition>(p_definition) = borrow<const torchfea::AssemblyDefinition>(p_source); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_part_parameters(
    torchfea_handle_assembly_definition *p_definition, const char *p_name, const torchfea_handle_tensor *p_nodes)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition)
                .set_part_parameters(name(p_name), torchfea::PartParameters(required(p_nodes).m_value));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_model_hash(
    const torchfea_handle_assembly_definition *p_definition, const char **p_out_hash)
{
    return output(p_out_hash,
                  [&]
                  {
                      thread_local std::string hash;
                      hash = borrow<const torchfea::AssemblyDefinition>(p_definition).get_model_hash();
                      return hash.c_str();
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_clone(const torchfea_handle_assembly_definition *p_definition,
                                                           torchfea_handle_assembly_definition **p_out_definition)
{
    return output(p_out_definition,
                  [&]
                  {
                      return reinterpret_cast<torchfea_handle_assembly_definition *>(new torchfea::AssemblyDefinition(
                          *borrow<const torchfea::AssemblyDefinition>(p_definition).clone()));
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_part_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_parts().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_part_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name,
        [&] { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_parts(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_part(torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              const torchfea_handle_part_definition *p_child)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition)
                .set_part(std::make_shared<torchfea::PartDefinition>(required(p_child).m_value), name(p_name));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_part(const torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              torchfea_handle_part_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_part_definition{
                          *borrow<const torchfea::AssemblyDefinition>(p_definition).get_parts().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_instance_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_instances().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_instance_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name,
        [&] { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_instances(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_instance(torchfea_handle_assembly_definition *p_definition,
                                                                  const char *p_name,
                                                                  const torchfea_handle_instance_definition *p_child)
{
    return invoke_api(
        [&]
        { borrow<torchfea::AssemblyDefinition>(p_definition).set_instance(required(p_child).m_value, name(p_name)); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_instance(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_instance_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_instance_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_instances().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_reference_point_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count, [&]
                  { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_reference_points().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_reference_point_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_reference_points(),
                                        p_index);
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_set_reference_point(
    torchfea_handle_assembly_definition *p_definition, const char *p_name,
    const torchfea_handle_reference_point_definition *p_child)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition)
                .set_reference_point(required(p_child).m_value, name(p_name));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_reference_point(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_reference_point_definition **p_out_child)
{
    return output(
        p_out_child,
        [&]
        {
            return new torchfea_handle_reference_point_definition{
                borrow<const torchfea::AssemblyDefinition>(p_definition).get_reference_points().at(name(p_name))};
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_constraint_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_constraints().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_constraint_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name, [&]
        { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_constraints(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_constraint(
    torchfea_handle_assembly_definition *p_definition, const char *p_name,
    const torchfea_handle_constraint_definition *p_child)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::AssemblyDefinition>(p_definition).set_constraint(required(p_child).m_value, name(p_name));
        });
}

torchfea_status torchfea_function_AssemblyDefinition_get_constraint(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_constraint_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_constraint_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_constraints().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_get_boundary_count(
    const torchfea_handle_assembly_definition *p_definition, size_t *p_out_count)
{
    return output(p_out_count,
                  [&] { return borrow<const torchfea::AssemblyDefinition>(p_definition).get_boundaries().size(); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_boundary_name(
    const torchfea_handle_assembly_definition *p_definition, const size_t p_index, const char **p_out_name)
{
    return output(
        p_out_name,
        [&] { return entry_name(borrow<const torchfea::AssemblyDefinition>(p_definition).get_boundaries(), p_index); });
}

torchfea_status torchfea_function_AssemblyDefinition_set_boundary(torchfea_handle_assembly_definition *p_definition,
                                                                  const char *p_name,
                                                                  const torchfea_handle_boundary_definition *p_child)
{
    return invoke_api(
        [&]
        { borrow<torchfea::AssemblyDefinition>(p_definition).set_boundary(required(p_child).m_value, name(p_name)); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_boundary(
    const torchfea_handle_assembly_definition *p_definition, const char *p_name,
    torchfea_handle_boundary_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_boundary_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_boundaries().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_AssemblyDefinition_set_load(torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              const torchfea_handle_load_definition *p_child)
{
    return invoke_api(
        [&] { borrow<torchfea::AssemblyDefinition>(p_definition).set_load(required(p_child).m_value, name(p_name)); });
}

torchfea_status torchfea_function_AssemblyDefinition_get_load(const torchfea_handle_assembly_definition *p_definition,
                                                              const char *p_name,
                                                              torchfea_handle_load_definition **p_out_child)
{
    return output(p_out_child,
                  [&]
                  {
                      return new torchfea_handle_load_definition{
                          borrow<const torchfea::AssemblyDefinition>(p_definition).get_loads().at(name(p_name))};
                  });
}

void torchfea_destroy_AssemblyDefinition(torchfea_handle_assembly_definition *p_handle)
{
    delete reinterpret_cast<torchfea::AssemblyDefinition *>(p_handle);
}

torchfea_status torchfea_function_Assembly_get_part(const torchfea_handle_assembly *p_assembly, const char *p_name,
                                                    const torchfea_handle_part **p_out_part)
{
    return output_view(p_out_part,
                       [&]() -> auto & { return borrow<const torchfea::Assembly>(p_assembly).get_part(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_num_gc_dofs(const torchfea_handle_assembly *p_assembly,
                                                           uint64_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Assembly>(p_assembly).get_num_gc_dofs(); });
}

torchfea_status torchfea_function_Assembly_get_num_rgc_dofs(const torchfea_handle_assembly *p_assembly,
                                                            uint64_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Assembly>(p_assembly).get_num_rgc_dofs(); });
}

torchfea_status torchfea_function_Assembly_get_load_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                              const char *p_name, int64_t *p_out_start,
                                                              int64_t *p_out_end)
{
    return output_slice(
        p_out_start, p_out_end,
        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_load(name(p_name)).get_rgc_slice(); });
}

torchfea_status torchfea_function_Assembly_get_constraint_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                                    const char *p_name, int64_t *p_out_start,
                                                                    int64_t *p_out_end)
{
    return output_slice(
        p_out_start, p_out_end,
        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_constraint(name(p_name)).get_rgc_slice(); });
}

torchfea_status torchfea_function_Assembly_get_boundary_rgc_slice(const torchfea_handle_assembly *p_assembly,
                                                                  const char *p_name, int64_t *p_out_start,
                                                                  int64_t *p_out_end)
{
    return output_slice(
        p_out_start, p_out_end,
        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_boundary(name(p_name)).get_rgc_slice(); });
}

torchfea_status torchfea_function_Assembly_get_rgc_slice(const torchfea_handle_assembly *p_assembly, const char *p_name,
                                                         int64_t *p_out_start, int64_t *p_out_end)
{
    return output_slice(p_out_start, p_out_end,
                        [&] { return borrow<const torchfea::Assembly>(p_assembly).get_rgc_slice(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_constraint_input_dofs(const torchfea_handle_assembly *p_assembly,
                                                                     const char *p_name,
                                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &constraint =
                          borrow<const torchfea::Assembly>(p_assembly).get_constraint(name(p_name));
                      return owned(torch::tensor(constraint.get_input_dofs(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_constraint_output_dofs(const torchfea_handle_assembly *p_assembly,
                                                                      const char *p_name,
                                                                      torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &constraint =
                          borrow<const torchfea::Assembly>(p_assembly).get_constraint(name(p_name));
                      return owned(torch::tensor(constraint.get_output_dofs(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_boundary_output_dofs(const torchfea_handle_assembly *p_assembly,
                                                                    const char *p_name,
                                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &boundary = borrow<const torchfea::Assembly>(p_assembly).get_boundary(name(p_name));
                      return owned(torch::tensor(boundary.get_output_dofs(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_free_rgc_indices(const torchfea_handle_assembly *p_assembly,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &assembly = borrow<const torchfea::Assembly>(p_assembly);
                      return owned(torch::tensor(assembly.get_free_rgc_indices(), torch::kLong));
                  });
}

torchfea_status torchfea_function_Assembly_get_initial_gc(const torchfea_handle_assembly *p_assembly,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Assembly>(p_assembly).get_initial_gc()); });
}

torchfea_status torchfea_function_Assembly_gc_to_rgc(const torchfea_handle_assembly *p_assembly,
                                                     const torchfea_handle_tensor *p_gc,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &assembly = borrow<const torchfea::Assembly>(p_assembly);
                      return owned(assembly.gc_to_rgc(tensor(p_gc).cpu()));
                  });
}

torchfea_status torchfea_function_Instance_get_element_rgc_indices(const torchfea_handle_instance *p_instance,
                                                                   const char *p_name,
                                                                   torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      return owned(torchfea::BaseElement::index_tensor(instance.get_element_rgc_indices(name(p_name))));
                  });
}

torchfea_status torchfea_function_Instance_get_element_gc_indices(const torchfea_handle_instance *p_instance,
                                                                  const char *p_name,
                                                                  torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      return owned(torchfea::BaseElement::index_tensor(instance.get_element_gc_indices(name(p_name))));
                  });
}

torchfea_status torchfea_function_Instance_get_nodes(const torchfea_handle_instance *p_instance,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Instance>(p_instance).get_nodes()); });
}

torchfea_status torchfea_function_Assembly_prepare(torchfea_handle_assembly *p_assembly)
{
    return invoke_api([&] { borrow<torchfea::Assembly>(p_assembly).prepare(); });
}

torchfea_status torchfea_function_Assembly_get_load(const torchfea_handle_assembly *p_assembly, const char *p_name,
                                                    const torchfea_handle_load **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<const torchfea::Assembly>(p_assembly).get_load(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_instance(const torchfea_handle_assembly *p_assembly, const char *p_name,
                                                        const torchfea_handle_instance **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Assembly>(p_assembly).get_instance(name(p_name)); });
}

torchfea_status torchfea_function_Assembly_get_reference_point(const torchfea_handle_assembly *p_assembly,
                                                               const char *p_name,
                                                               const torchfea_handle_reference_point **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Assembly>(p_assembly).get_reference_point(name(p_name)); });
}

torchfea_status torchfea_function_Instance_get_translation(const torchfea_handle_instance *p_instance,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto value = borrow<const torchfea::Instance>(p_instance).get_parameters().m_translation;
                      return owned(value.defined() ? value : torch::zeros({3}, torch::kDouble));
                  });
}

torchfea_status torchfea_function_Instance_get_rotation(const torchfea_handle_instance *p_instance,
                                                        torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto value = borrow<const torchfea::Instance>(p_instance).get_parameters().m_rotation;
                      return owned(value.defined() ? value : torch::zeros({3}, torch::kDouble));
                  });
}

torchfea_status torchfea_function_ReferencePoint_get_node(const torchfea_handle_reference_point *p_point,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::ReferencePoint>(p_point).get_parameters().m_node); });
}

torchfea_status torchfea_function_Assembly_is_prepared(const torchfea_handle_assembly *p_assembly,
                                                       int32_t *p_out_prepared)
{
    return output(p_out_prepared, [&] { return borrow<const torchfea::Assembly>(p_assembly).is_prepared() ? 1 : 0; });
}

torchfea_status torchfea_function_Instance_get_selected_nodes(const torchfea_handle_instance *p_instance,
                                                              const torchfea_handle_tensor *p_indices,
                                                              torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      const auto rows = tensor(p_indices).to(instance.get_device());
                      check_instance_node_indices(instance, rows);
                      return owned(instance.get_nodes(rows));
                  });
}

torchfea_status torchfea_function_Instance_get_node_rgc_indices(const torchfea_handle_instance *p_instance,
                                                                const torchfea_handle_tensor *p_indices,
                                                                torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      const auto rows = tensor(p_indices).to(instance.get_device());
                      check_instance_node_indices(instance, rows);
                      return owned(instance.get_node_rgc_indices(rows));
                  });
}

torchfea_status torchfea_function_Instance_get_local_displacement(const torchfea_handle_instance *p_instance,
                                                                  const torchfea_handle_tensor *p_rgc,
                                                                  torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &instance = borrow<const torchfea::Instance>(p_instance);
                      const at::AutoGradMode guard(true);
                      return owned(instance.get_local_displacement(displacements(instance, p_rgc, false)));
                  });
}

torchfea_status torchfea_function_ReferencePoint_get_translation_indices(const torchfea_handle_reference_point *p_point,
                                                                         torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::ReferencePoint>(p_point).get_translation_indices()); });
}

torchfea_status torchfea_function_Assembly_apply(torchfea_handle_assembly *p_component,
                                                 const torchfea_handle_work_condition *p_start,
                                                 const torchfea_handle_work_condition *p_target, const double p_alpha)
{
    return invoke_api(
        [&]
        {
            borrow<torchfea::Assembly>(p_component)
                .apply(p_start ? &p_start->m_value : nullptr, required(p_target).m_value, p_alpha);
        });
}

torchfea_status torchfea_function_Assembly_assemble_rgc_force(const torchfea_handle_assembly *p_component,
                                                              const torchfea_handle_tensor *p_gc,
                                                              torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return owned(component.assemble_rgc_force(tensor(p_gc).to(component.get_device())));
                  });
}

torchfea_status torchfea_function_Assembly_assemble_gc_force(const torchfea_handle_assembly *p_component,
                                                             const torchfea_handle_tensor *p_gc,
                                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return owned(component.assemble_gc_force(tensor(p_gc).to(component.get_device())));
                  });
}

torchfea_status torchfea_function_Assembly_total_potential_energy(const torchfea_handle_assembly *p_component,
                                                                  const torchfea_handle_tensor *p_gc,
                                                                  torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return owned(component.total_potential_energy(tensor(p_gc).to(component.get_device())));
                  });
}

torchfea_status torchfea_function_Assembly_get_rgc(const torchfea_handle_assembly *p_component,
                                                   torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Assembly>(p_component).get_rgc()); });
}

torchfea_status torchfea_function_Assembly_assemble_gc_system(const torchfea_handle_assembly *p_component,
                                                              const torchfea_handle_tensor *p_gc,
                                                              torchfea_handle_system **p_out_system)
{
    return output(p_out_system,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return new torchfea_handle_system{
                          component.assemble_gc_system(tensor(p_gc).to(component.get_device()))};
                  });
}

torchfea_status torchfea_function_Assembly_assemble_rgc_system(const torchfea_handle_assembly *p_component,
                                                               const torchfea_handle_tensor *p_gc,
                                                               torchfea_handle_system **p_out_system)
{
    return output(p_out_system,
                  [&]
                  {
                      const auto &component = prepared_assembly(p_component);
                      return new torchfea_handle_system{
                          component.assemble_rgc_system(tensor(p_gc).to(component.get_device()))};
                  });
}

torchfea_status torchfea_function_Instance_get_rotation_matrix(const torchfea_handle_instance *p_component,
                                                               torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&] { return owned(borrow<const torchfea::Instance>(p_component).get_rotation_matrix()); });
}

torchfea_status torchfea_function_Instance_get_potential_energy(const torchfea_handle_instance *p_component,
                                                                const torchfea_handle_tensor *p_rgc,
                                                                torchfea_handle_tensor **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::Instance>(p_component);
                      return owned(component.get_potential_energy(displacements(component, p_rgc)));
                  });
}

torchfea_status torchfea_function_Instance_get_force(const torchfea_handle_instance *p_component,
                                                     const torchfea_handle_tensor *p_rgc,
                                                     torchfea_handle_tensor **p_out_force_indices,
                                                     torchfea_handle_tensor **p_out_force_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::Instance>(p_component);
                              const auto response = component.get_force(displacements(component, p_rgc));
                              return std::array{response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_Instance_get_force_and_tangent(const torchfea_handle_instance *p_component,
                                                                 const torchfea_handle_tensor *p_rgc,
                                                                 torchfea_handle_tensor **p_out_force_indices,
                                                                 torchfea_handle_tensor **p_out_force_values,
                                                                 torchfea_handle_tensor **p_out_indices,
                                                                 torchfea_handle_tensor **p_out_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values, p_out_indices, p_out_values},
                          [&]
                          {
                              const auto &component = borrow<const torchfea::Instance>(p_component);
                              const auto response = component.get_force_and_tangent(displacements(component, p_rgc));
                              return std::array{response.m_force.m_indices.clone(), response.m_force.m_values.clone(),
                                                response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_System_get_force(const torchfea_handle_system *p_system,
                                                   torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_system).m_value.m_force); });
}

torchfea_status torchfea_function_System_get_indices(const torchfea_handle_system *p_system,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_system).m_value.m_indices); });
}

torchfea_status torchfea_function_System_get_values(const torchfea_handle_system *p_system,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_system).m_value.m_values); });
}

void torchfea_destroy_System(torchfea_handle_system *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_Assembly_get_device(const torchfea_handle_assembly *p_component,
                                                      const char **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      thread_local std::string device;
                      device = borrow<const torchfea::Assembly>(p_component).get_device().str();
                      return device.c_str();
                  });
}
} // extern "C"
