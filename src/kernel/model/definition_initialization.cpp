#include "model/definition_initialization.h"
#include "model/elements/dimension3/base.h"
#include "utils/rotation.h"

namespace torchfea
{
    using Value = c10::IValue;

    at::Tensor numeric_tensor(const Value &p_value, at::ScalarType p_dtype)
    {
        if (p_value.isTensor())
            return p_value.toTensor().to(at::kCPU, p_dtype);
        if (p_value.isList() || p_value.isTuple())
        {
            const auto sequence =
                p_value.isList() ? p_value.toListRef() : p_value.toTupleRef().elements().asArrayRef();
            std::vector<at::Tensor> values;
            values.reserve(sequence.size());
            for (const auto &entry : sequence)
                values.push_back(numeric_tensor(entry, p_dtype));
            return values.empty() ? at::empty({0}, p_dtype) : at::stack(values);
        }
        TORCH_CHECK_VALUE(p_value.isScalar(), "Expected a numeric scalar, sequence or tensor");
        return at::scalar_tensor(p_value.toScalar(), p_dtype);
    }

    void set_reference_node(DefinitionFields &p_fields, const Value &p_node)
    {
        p_fields.write(&ReferencePointMembers::m_node,
                       p_node.isNone() ? Value{} : Value(numeric_tensor(p_node, at::kDouble)));
    }

    void initialize_base_members(DefinitionFields &p_fields)
    {
        if (p_fields.supports(DefinitionClass::BaseObj))
        {
            p_fields.write(&ObjectMembers::m_enabled, true);
            p_fields.write(&ObjectMembers::m_index_start, {});
            p_fields.write(&ObjectMembers::m_rgc_index, {});
            p_fields.write(&ObjectMembers::m_rgc_requirements, std::vector<int64_t>{0});
        }
        if (p_fields.supports(DefinitionClass::BaseLoad))
        {
            p_fields.write(&AssemblyIndicesMembers::m_indices_matrix, at::zeros({2, 0}, at::kInt));
            p_fields.write(&AssemblyIndicesMembers::m_index_matrix_coalesce, at::zeros({0}, at::kInt));
            p_fields.write(&LoadMembers::m_parameter_storage, at::empty({0}, at::kDouble));
        }
        if (p_fields.supports(DefinitionClass::ContinuousLoad))
            p_fields.write(&LoadMembers::m_continuation_factor, 1.);
    }

    void initialize_reference_point(DefinitionFields &p_fields, const c10::IValue &p_node)
    {
        set_reference_node(p_fields, p_node);
        p_fields.write(&ObjectMembers::m_rgc_requirements, 6);
    }

    void initialize_instance(DefinitionFields &p_fields, const std::string &p_part_name,
                             const c10::IValue &p_translation, const c10::IValue &p_rotation)
    {
        p_fields.write(&InstanceMembers::m_part_name, p_part_name);
        p_fields.write(&InstanceMembers::m_part, {});
        const auto dtype = c10::get_default_dtype_as_scalartype();
        const auto translation =
            p_translation.isNone() ? at::zeros({3}, dtype) : numeric_tensor(p_translation, dtype);
        const auto angles = p_rotation.isNone() ? at::zeros({3}, dtype) : numeric_tensor(p_rotation, dtype);
        p_fields.write(&InstanceMembers::m_translation, translation);
        p_fields.write(&InstanceMembers::m_rotation, angles);
        if (angles.ne(0).any().item<bool>())
        {
            TORCH_CHECK_VALUE(angles.sizes() == at::IntArrayRef({3}) && angles.isfinite().all().item<bool>(),
                              "rotation_vector must contain 3 finite numbers.");
            p_fields.write(&InstanceMembers::m_rotation_matrix, rotation(angles));
        }
        else
            p_fields.write(&InstanceMembers::m_rotation_matrix, {});
    }

    void initialize_surfaces(DefinitionFields &p_fields)
    {
        p_fields.set_faces(FaceTables{});
    }

    void initialize_part(DefinitionFields &p_fields, const at::Tensor &p_nodes)
    {
        const auto surfaces = c10::make_intrusive<DefinitionFields>("_Surfaces");
        initialize_surfaces(*surfaces);
        p_fields.write(&PartMembers::m_nodes, p_nodes);
        p_fields.write(&PartMembers::m_elems, c10::make_intrusive<DefinitionRegistry>());
        p_fields.write(&MeshSetsMembers::m_set_nodes, IndexTables{});
        p_fields.write(&MeshSetsMembers::m_set_elements, IndexTables{});
        p_fields.write(&PartMembers::m_surfaces, surfaces);
        p_fields.write(&PartMembers::m_exterior_surface, "extern");
        p_fields.write(&PartMembers::m_mass_matrix_indices, {});
        p_fields.write(&PartMembers::m_mass_matrix_values, {});
        p_fields.set_midpoints(at::empty({0, 3}, at::kLong));
        p_fields.write(&PartMembers::m_mid_pt_idxmap_torch, {});
    }

    void initialize_base_element(DefinitionFields &p_fields, const at::Tensor &p_elems_index,
                                 const at::Tensor &p_elems)
    {
        p_fields.write(&ElementMembers::m_elems_index, p_elems_index);
        p_fields.write(&ElementMembers::m_connectivity, p_elems);
        p_fields.write(&ElementMembers::m_materials, c10::make_intrusive<DefinitionRegistry>());
        p_fields.write(&MeshSetsMembers::m_material_element_indices, IndexTables{});
        p_fields.write(&ElementMembers::m_density, {});
    }

    void prepare_part(DefinitionFields &p_part)
    {
        const auto nodes = p_part.read(&PartMembers::m_nodes).toTensor();
        const auto blocks = p_part.read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
        for (const auto &[block_name, block] : blocks->entries())
            if (block->supports(DefinitionClass::Element3D))
                Element3D::prepare_definition(*block, nodes);
    }

}
