#include "model/constraints/coordinate_fields.h"
#include "model/boundarys/boundary_condition.h"
#include "model/constraints/couple.h"
#include "utils/rotation.h"
#include <torch/library.h>

namespace torchfea
{

    namespace
    {
        /// Applies the default component selection and keeps empty lists typed for the solver.
        c10::IValue boundary_components(const c10::IValue &p_components, std::vector<int64_t> p_defaults)
        {
            if (p_components.isNone())
                return p_defaults;
            if (p_components.isList() && p_components.toListRef().empty())
                return std::vector<int64_t>{};
            return p_components;
        }
    }
    void initialize_boundary_condition(DefinitionFields &p_fields, const std::string &p_instance_name,
                                       const std::string &p_set_nodes_name, const c10::IValue &p_components)
    {
        p_fields.write(&SelectionMembers::m_instance_name, p_instance_name);
        p_fields.write(&SelectionMembers::m_set_nodes_name, p_set_nodes_name);
        p_fields.write(&BoundaryMembers::m_dof_indices, boundary_components(p_components, {0, 1, 2}));
    }

    void initialize_boundary_condition_rp(DefinitionFields &p_fields, const std::string &p_rp_name,
                                          const c10::IValue &p_components)
    {
        p_fields.write(&SelectionMembers::m_rp_name, p_rp_name);
        p_fields.write(&BoundaryMembers::m_dof_indices,
                       boundary_components(p_components, {0, 1, 2, 3, 4, 5}));
    }

    void initialize_couple(DefinitionFields &p_fields, const std::string &p_instance_name,
                           const std::string &p_set_nodes_name, const std::string &p_rp_name)
    {
        p_fields.write(&SelectionMembers::m_instance_name, p_instance_name);
        p_fields.write(&SelectionMembers::m_set_nodes_name, p_set_nodes_name);
        p_fields.write(&SelectionMembers::m_rp_name, p_rp_name);
        p_fields.write(&CoupleMembers::m_node_lookup, {});
    }

    using Fields = c10::intrusive_ptr<DefinitionFields>;

    void initialize_condition(const Fields &p_object,
                              const c10::intrusive_ptr<AssemblyDefinition> &p_assembly)
    {
        const bool couple = p_object->m_type == "Couple";
        if (couple || p_object->m_type == "Boundary_Condition_RP")
        {
            const auto rp = p_assembly->reference_points()->get(
                p_object->read(&SelectionMembers::m_rp_name).toStringRef());
            if (couple)
                p_object->write(&CoupleMembers::m_reference_index, rp->read(&ObjectMembers::m_rgc_index));
            else
                p_object->write(&BoundaryMembers::m_constraint_index, rp->read(&ObjectMembers::m_rgc_index));
            if (!couple)
                return;
        }
        const auto instance =
            p_assembly->instances()->get(p_object->read(&SelectionMembers::m_instance_name).toStringRef());
        const auto part =
            p_assembly->parts()->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
        const auto rows = part->index_set(&MeshSetsMembers::m_set_nodes,
                                          p_object->read(&SelectionMembers::m_set_nodes_name).toStringRef());
        const auto index = instance->read(&ObjectMembers::m_rgc_index);
        if (!couple)
        {
            p_object->write(&BoundaryMembers::m_index_nodes, rows);
            p_object->write(&BoundaryMembers::m_constraint_index, index);
            return;
        }
        const auto selected = std::get<0>(rows.sort());
        const auto nodes = placed_nodes(part->read(&PartMembers::m_nodes).toTensor(),
                                        instance->read(&InstanceMembers::m_rotation).toOptional<Tensor>(),
                                        instance->read(&InstanceMembers::m_translation).toOptional<Tensor>());
        const auto rp =
            p_assembly->reference_points()->get(p_object->read(&SelectionMembers::m_rp_name).toStringRef());
        p_object->write(&CoupleMembers::m_node_indices, selected);
        p_object->write(&CoupleMembers::m_couple_index, index);
        p_object->write(&SelectionMembers::m_instance_rgc_index, index);
        p_object->write(&CoupleMembers::m_ref_location,
                        nodes.index_select(0, selected.to(at::kLong)) -
                            rp->read(&ReferencePointMembers::m_node).toTensor());
        p_object->write(&CoupleMembers::m_node_lookup, {});
    }

    namespace
    {
        /// Reads component indices from current lists or legacy tuple-valued definitions.
        std::vector<int64_t> axes(const Fields &p_object)
        {
            const auto value = p_object->read(&BoundaryMembers::m_dof_indices);
            if (!value.isTuple())
                return value.toIntVector();
            std::vector<int64_t> result;
            for (const auto &axis : value.toTupleRef().elements())
                result.push_back(axis.toInt());
            return result;
        }
        /// Resolves the affected block and applies the exact rigid or Dirichlet projection.
        std::tuple<int64_t, Tensor> condition_coordinate(const Fields &p_obj,
                                                         const std::vector<Tensor> &p_rgc)
        {
            if (p_obj->m_type == "Couple")
            {
                const auto index = p_obj->read(&CoupleMembers::m_couple_index).toInt();
                return {index, rigid_displacement(
                                   p_rgc.at(index), p_obj->read(&CoupleMembers::m_node_indices).toTensor(),
                                   p_rgc.at(p_obj->read(&CoupleMembers::m_reference_index).toInt()),
                                   p_obj->read(&CoupleMembers::m_ref_location).toTensor())};
            }
            const auto index = p_obj->read(&BoundaryMembers::m_constraint_index).toInt();
            const auto rows = p_obj->m_type == "Boundary_Condition"
                                  ? p_obj->read(&BoundaryMembers::m_index_nodes).toOptional<Tensor>()
                                  : std::nullopt;
            return {index, project_components(p_rgc.at(index), rows, axes(p_obj))};
        }

        /// Writes required or eliminated components into the caller's existing mask storage.
        void condition_masks(const Fields &p_obj, const std::vector<Tensor> &p_masks)
        {
            if (p_obj->m_type == "Couple")
            {
                mark_components(p_masks.at(p_obj->read(&CoupleMembers::m_couple_index).toInt()),
                                p_obj->read(&CoupleMembers::m_node_indices).toTensor(), {}, false);
                mark_components(p_masks.at(p_obj->read(&CoupleMembers::m_reference_index).toInt()), {}, {},
                                true);
            }
            else if (p_obj->m_type == "BodyForce")
            {
                const auto block =
                    p_obj->read(&BodyForceMembers::m_element).toCustomClass<DefinitionFields>();
                mark_components(p_masks.at(0), block->read(&ElementMembers::m_connectivity).toTensor(), {},
                                true);
            }
            else if (p_obj->m_type == "Concentrate_Force" || p_obj->m_type == "Moment")
            {
                const std::vector<int64_t> axes =
                    p_obj->m_type == "Moment" ? std::vector<int64_t>{3, 4, 5} : std::vector<int64_t>{0, 1, 2};
                mark_components(p_masks.at(p_obj->read(&LoadMembers::m_rp_index).toInt()), {}, axes, true);
            }
            else
            {
                const auto rows = p_obj->m_type == "Boundary_Condition"
                                      ? p_obj->read(&BoundaryMembers::m_index_nodes).toOptional<Tensor>()
                                      : std::nullopt;
                mark_components(p_masks.at(p_obj->read(&BoundaryMembers::m_constraint_index).toInt()), rows,
                                axes(p_obj), false);
            }
        }

        /// Returns the coupling input or output rows in the enclosing coordinate layout.
        Tensor couple_dofs(const Fields &p_obj, const std::vector<int64_t> &p_offsets, bool p_input)
        {
            if (p_input)
            {
                const auto start = p_offsets.at(p_obj->read(&CoupleMembers::m_reference_index).toInt());
                return at::arange(start, start + 6, at::kLong);
            }
            const auto rows = p_obj->read(&CoupleMembers::m_node_indices).toTensor().to(at::kLong);
            const auto start = p_offsets.at(p_obj->read(&SelectionMembers::m_instance_rgc_index).toInt());
            return (start + 3 * rows.unsqueeze(-1) + at::arange(3, rows.options())).flatten();
        }

        /// Returns analytic rotation derivatives at the coupled reference point.
        std::tuple<Tensor, Tensor> couple_derivatives(const Fields &p_obj, const std::vector<Tensor> &p_rgc)
        {
            return offset_derivatives(
                p_rgc.at(p_obj->read(&CoupleMembers::m_reference_index).toInt()).slice(0, 3),
                p_obj->read(&CoupleMembers::m_ref_location).toTensor());
        }

        /// Reduces the force and optional tangent in the saved assembly layout.
        c10::IValue couple_response(const Fields &p_obj, const std::vector<int64_t> &p_offsets,
                                    const std::vector<Tensor> &p_rgc, const Tensor &p_residual,
                                    const std::optional<Tensor> &p_indices,
                                    const std::optional<Tensor> &p_values, bool p_only_force)
        {
            TORCH_CHECK_VALUE(p_only_force || (p_indices && p_values),
                              "K_indices and K_values must be provided when if_onlyforce is False");
            const auto instance = p_obj->read(&SelectionMembers::m_instance_rgc_index).toInt();
            const auto start = p_offsets.at(instance);
            const auto [first, second] = couple_derivatives(p_obj, p_rgc);
            const auto result = reduce_couple(
                p_obj->read(&CoupleMembers::m_node_indices)
                    .toTensor()
                    .to(p_residual.options().dtype(at::kLong)),
                first, second, p_residual, start,
                p_offsets.at(p_obj->read(&CoupleMembers::m_reference_index).toInt()),
                (p_offsets.at(instance + 1) - start) / 3, p_only_force ? std::nullopt : p_indices,
                p_only_force ? std::nullopt : p_values);
            if (p_only_force)
                return std::get<0>(result);
            return result;
        }
        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("initialize_condition", TORCH_FN(initialize_condition));
            m.def("condition_coordinate", TORCH_FN(condition_coordinate));
            m.def("condition_masks", TORCH_FN(condition_masks));
            m.def("couple_dofs", TORCH_FN(couple_dofs));
            m.def("couple_response", TORCH_FN(couple_response));
        }
    } // namespace
} // namespace torchfea
