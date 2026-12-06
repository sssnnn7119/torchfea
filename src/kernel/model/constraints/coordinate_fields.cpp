#include "model/constraints/coordinate_fields.h"
#include "model/boundarys/boundary_condition.h"
#include "model/constraints/couple.h"
#include "utils/rotation.h"
#include <torch/library.h>
#include "model/instance.h"
#include <algorithm>
#include <stdexcept>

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

    void initialize_condition(DefinitionFields &p_object, const Assembly &p_assembly)
    {
        const bool couple = p_object.m_type == "Couple";
        if (couple || p_object.m_type == "Boundary_Condition_RP")
        {
            const auto rp = p_assembly.registry("rp")->get(
                p_object.read(&SelectionMembers::m_rp_name).toStringRef());
            if (couple)
                p_object.write(&CoupleMembers::m_reference_index, rp->read(&ObjectMembers::m_rgc_index));
            else
                p_object.write(&BoundaryMembers::m_constraint_index, rp->read(&ObjectMembers::m_rgc_index));
            if (!couple)
                return;
        }
        const auto instance =
            p_assembly.registry("instance")->get(p_object.read(&SelectionMembers::m_instance_name).toStringRef());
        const auto part =
            p_assembly.registry("part")->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
        const auto rows = part->index_set(&MeshSetsMembers::m_set_nodes,
                                          p_object.read(&SelectionMembers::m_set_nodes_name).toStringRef());
        const auto index = instance->read(&ObjectMembers::m_rgc_index);
        if (!couple)
        {
            p_object.write(&BoundaryMembers::m_index_nodes, rows);
            p_object.write(&BoundaryMembers::m_constraint_index, index);
            return;
        }
        const auto selected = std::get<0>(rows.sort());
        const auto nodes = placed_nodes(part->read(&PartMembers::m_nodes).toTensor(),
                                        instance->read(&InstanceMembers::m_rotation).toOptional<Tensor>(),
                                        instance->read(&InstanceMembers::m_translation).toOptional<Tensor>());
        const auto rp =
            p_assembly.registry("rp")->get(p_object.read(&SelectionMembers::m_rp_name).toStringRef());
        p_object.write(&CoupleMembers::m_node_indices, selected);
        p_object.write(&CoupleMembers::m_couple_index, index);
        p_object.write(&SelectionMembers::m_instance_rgc_index, index);
        p_object.write(&CoupleMembers::m_ref_location,
                        nodes.index_select(0, selected.to(at::kLong)) -
                            rp->read(&ReferencePointMembers::m_node).toTensor());
        p_object.write(&CoupleMembers::m_node_lookup, {});
    }

    Tensor couple_dofs(const DefinitionFields &p_couple, const std::vector<int64_t> &p_offsets, bool p_input)
    {
        if (p_input)
        {
            const auto reference_index = p_couple.read(&CoupleMembers::m_reference_index).toInt();
            const auto reference_start = p_offsets.at(reference_index);
            return at::arange(reference_start, reference_start + 6, at::kLong);
        }
        const auto node_indices = p_couple.read(&CoupleMembers::m_node_indices).toTensor().to(at::kLong);
        const auto instance_index = p_couple.read(&SelectionMembers::m_instance_rgc_index).toInt();
        const auto instance_start = p_offsets.at(instance_index);
        return (instance_start + 3 * node_indices.unsqueeze(-1) + at::arange(3, node_indices.options())).flatten();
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

        /// Returns analytic rotation derivatives at the coupled reference point.
        std::tuple<Tensor, Tensor> couple_derivatives(const Fields &p_obj, const std::vector<Tensor> &p_rgc)
        {
            return offset_derivatives(
                p_rgc.at(p_obj->read(&CoupleMembers::m_reference_index).toInt()).slice(0, 3),
                p_obj->read(&CoupleMembers::m_ref_location).toTensor());
        }

        /// Adds one rigid coupling's reference-point residual, cross terms and 6x6 tangent to a COO assembly.
        ///
        /// @param[in] p_nodes Indices of the coupled nodes within the instance.
        /// @param[in] p_first First derivative of the coupling kinematics.
        /// @param[in] p_second Second derivative of the coupling kinematics.
        /// @param[in] p_residual Assembled residual in the current coordinate basis.
        /// @param[in] p_node_start First nodal degree of freedom of the instance.
        /// @param[in] p_rp_start First degree of freedom of the reference point.
        /// @param[in] p_node_count Number of mesh nodes in the indexed region.
        /// @param[in] p_indices Optional COO tangent indices in assembly order.
        /// @param[in] p_values Values corresponding to the entries in index order.
        /// @return Residual and COO tangent contributions from this coupling.
        std::tuple<Tensor, Tensor, Tensor> reduce_couple(const Tensor &p_nodes, const Tensor &p_first,
                                                         const Tensor &p_second, const Tensor &p_residual,
                                                         int64_t p_node_start, int64_t p_rp_start,
                                                         int64_t p_node_count,
                                                         const std::optional<Tensor> &p_indices,
                                                         const std::optional<Tensor> &p_values)
        {
            using namespace at::indexing;
            auto force = at::zeros_like(p_residual);
            auto empty_indices = p_nodes.new_empty({2, 0}), empty_values = p_residual.new_empty({0});
            const int64_t n = p_nodes.numel();
            if (!n)
                return {force, empty_indices, empty_values};
            const auto axes = at::arange(3, p_nodes.options());
            const auto dofs = p_node_start + 3 * p_nodes.unsqueeze(1) + axes;
            const auto nodal = p_residual.index({dofs});
            const auto reaction = at::cat({nodal.sum(0), at::einsum("na,nai->i", {nodal, p_first})});
            force.narrow(0, p_rp_start, 6).copy_(reaction);
            if (!p_indices || !p_values)
                return {force, empty_indices, empty_values};
            const auto lookup = at::full({p_node_count}, -1, p_nodes.options())
                                    .index_copy(0, p_nodes, at::arange(n, p_nodes.options()));
            const auto local = *p_indices - p_node_start;
            const auto nodes = at::floor_divide(local, 3);
            const auto pos = lookup.index({nodes.clamp(0, p_node_count - 1)});
            const auto coupled = (nodes >= 0) & (nodes < p_node_count) & (pos >= 0);
            const auto components = local.remainder(3);
            const auto boundary = coupled[0] ^ coupled[1], internal = coupled[0] & coupled[1];
            const auto row = coupled[0].index({boundary});
            const auto index = at::where(row, pos[0].index({boundary}), pos[1].index({boundary}));
            const auto axis = at::where(row, components[0].index({boundary}), components[1].index({boundary}));
            const auto coeff = at::cat({p_values->new_ones({axis.numel(), 1}), p_first.index({index, axis})}, 1);
            const auto rp = p_rp_start + at::cat({axis.unsqueeze(1), (3 + axes).expand({axis.numel(), 3})}, 1);
            const auto outside =
                at::where(row, (*p_indices)[1].index({boundary}), (*p_indices)[0].index({boundary})).unsqueeze(1);
            const auto cross = at::stack({at::where(row.unsqueeze(1), rp, outside).flatten(),
                                          at::where(row.unsqueeze(1), outside, rp).flatten()});
            const auto jac = at::cat({at::eye(3, p_first.options()).expand({n, 3, 3}), p_first}, -1);
            const auto left = jac.index({pos[0].index({internal}), components[0].index({internal})});
            const auto right = jac.index({pos[1].index({internal}), components[1].index({internal})});
            const auto block = left.t().matmul(p_values->index({internal}).unsqueeze(1) * right) +
                               at::constant_pad_nd(at::einsum("na,naij->ij", {nodal, p_second}), {3, 0, 3, 0}, 0);
            const auto six = p_rp_start + at::arange(6, p_nodes.options());
            const auto indices = at::stack({six.repeat_interleave(6), six.repeat({6})});
            return {force, at::cat({cross, indices}, 1),
                    at::cat({(coeff * p_values->index({boundary}).unsqueeze(1)).flatten(), block.flatten()})};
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
            m.def("condition_coordinate", TORCH_FN(condition_coordinate));
            m.def("condition_masks", TORCH_FN(condition_masks));
            m.def("couple_dofs", [](const Fields &p_couple, const std::vector<int64_t> &p_offsets,
                                     bool p_input) { return couple_dofs(*p_couple, p_offsets, p_input); });
            m.def("couple_response", TORCH_FN(couple_response));
        }
    } // namespace

    Couple::Couple(std::string p_instance, std::string p_node_set, int p_reference_point, std::string p_name)
        : m_instance(std::move(p_instance)), m_node_set(std::move(p_node_set)),
          m_reference_point(p_reference_point), m_name(std::move(p_name)) {}

    void Couple::assign_owners(const Instance &p_instance, size_t p_reference_count,
                               std::span<int> p_owners) const
    {
        if (m_reference_point < 0 || static_cast<size_t>(m_reference_point) >= p_reference_count)
            throw std::invalid_argument("Invalid coupling target");
        const auto node_set = p_instance.m_part->table_name(m_instance, m_node_set);
        for (int node_index : p_instance.require_node_set(node_set))
        {
            if (p_owners[node_index] >= 0)
                throw std::invalid_argument("Overlapping boundary/coupling");
            p_owners[node_index] = m_reference_point;
        }
    }

    std::vector<int> coupled_node_owners(const Instance &p_instance, const std::vector<Couple> &p_constraints,
                                         std::size_t p_reference_count)
    {
        std::vector<int> owners(p_instance.m_part->m_nodes.size(), -1);

        for (const auto &couple : p_constraints)
            couple.assign_owners(p_instance, p_reference_count, owners);
        return owners;
    }
} // namespace torchfea
