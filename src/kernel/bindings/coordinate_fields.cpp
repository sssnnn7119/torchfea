#include "bindings/coordinate_fields.h"
#include "model/boundarys/boundary_condition.h"
#include "model/boundarys/boundary_condition_rp.h"
#include <torch/library.h>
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

    std::unique_ptr<BaseBoundary> DefinitionFields::boundary(bool p_initialized) const
    {
        const auto selection = this->read(&BoundaryMembers::m_dof_indices);
        std::vector<int64_t> axes;
        if (selection.isTuple())
        {
            for (const auto &axis : selection.toTupleRef().elements())
                axes.push_back(axis.toInt());
        }
        else
            axes = selection.toIntVector();

        std::unique_ptr<BaseBoundary> object;
        if (this->m_type == "Boundary_Condition_RP")
            object = std::make_unique<Boundary_Condition_RP>(this->read(&SelectionMembers::m_rp_name).toStringRef(),
                                                             std::move(axes));
        else
            object = std::make_unique<Boundary_Condition>(this->read(&SelectionMembers::m_instance_name).toStringRef(),
                                                           this->read(&SelectionMembers::m_set_nodes_name).toStringRef(),
                                                           std::move(axes));
        if (p_initialized)
        {
            object->m_constraint_index = this->read(&BoundaryMembers::m_constraint_index).toInt();
            if (this->m_type != "Boundary_Condition_RP")
                object->m_index_nodes = this->read(&BoundaryMembers::m_index_nodes).toTensor();
        }
        return object;
    }

    void DefinitionFields::initialize_boundary(const Assembly &p_assembly)
    {
        auto object = this->boundary(false);
        object->set_RGC_index(this->get_object_field(ObjectMembers::m_RGC_index).value());
        object->initialize(p_assembly);
        this->write(&BoundaryMembers::m_constraint_index, object->m_constraint_index);
        if (object->m_index_nodes)
            this->write(&BoundaryMembers::m_index_nodes, *object->m_index_nodes);
    }

    Couple DefinitionFields::couple(at::IntArrayRef p_offsets) const
    {
        Couple object(this->read(&SelectionMembers::m_instance_name).toStringRef(),
                      this->read(&SelectionMembers::m_set_nodes_name).toStringRef(),
                      this->read(&SelectionMembers::m_rp_name).toStringRef());
        object.m_couple_index = this->read(&CoupleMembers::m_couple_index).toInt();
        object.m_instance_RGC_index = this->read(&SelectionMembers::m_instance_rgc_index).toInt();
        object.m_rp_index = this->read(&CoupleMembers::m_reference_index).toInt();
        object.m_indexNodes = this->read(&CoupleMembers::m_node_indices).toTensor();
        object.m_ref_location = this->read(&CoupleMembers::m_ref_location).toTensor();
        if (!p_offsets.empty())
        {
            object.m_node_start = p_offsets.at(object.m_instance_RGC_index);
            object.m_rp_start = p_offsets.at(object.m_rp_index);
            object.m_node_count = (p_offsets.at(object.m_instance_RGC_index + 1) - object.m_node_start) / 3;
        }
        return object;
    }

    void DefinitionFields::initialize_couple(const Assembly &p_assembly)
    {
        Couple object(this->read(&SelectionMembers::m_instance_name).toStringRef(),
                      this->read(&SelectionMembers::m_set_nodes_name).toStringRef(),
                      this->read(&SelectionMembers::m_rp_name).toStringRef());
        object.set_RGC_index(this->get_object_field(ObjectMembers::m_RGC_index).value());
        object.initialize(p_assembly);
        this->write(&CoupleMembers::m_reference_index, object.m_rp_index);
        this->write(&CoupleMembers::m_node_indices, object.m_indexNodes);
        this->write(&CoupleMembers::m_couple_index, object.m_couple_index);
        this->write(&SelectionMembers::m_instance_rgc_index, object.m_instance_RGC_index);
        this->write(&CoupleMembers::m_ref_location, object.m_ref_location);
        this->write(&CoupleMembers::m_node_lookup, {});
    }

    void initialize_condition(DefinitionFields &p_object, const Assembly &p_assembly)
    {
        if (p_object.m_type == "Couple")
            p_object.initialize_couple(p_assembly);
        else
            p_object.initialize_boundary(p_assembly);
    }

    Tensor couple_dofs(const DefinitionFields &p_couple, const std::vector<int64_t> &p_offsets, bool p_input)
    {
        const auto object = p_couple.couple(p_offsets);
        return p_input ? object.get_input_dofs() : object.get_output_dofs();
    }

    std::tuple<int64_t, Tensor> condition_coordinate(const Fields &p_obj,
                                                     const std::vector<Tensor> &p_rgc)
    {
        if (p_obj->m_type == "Couple")
        {
            const auto index = p_obj->read(&CoupleMembers::m_couple_index).toInt();
            return {index, p_obj->couple().modify_RGC(p_rgc).at(index)};
        }
        const auto index = p_obj->read(&BoundaryMembers::m_constraint_index).toInt();
        return {index, p_obj->boundary()->modify_RGC(p_rgc).at(index)};
    }

    namespace
    {
        /// Writes required or eliminated components into the caller's existing mask storage.
        void condition_masks(const Fields &p_obj, const std::vector<Tensor> &p_masks)
        {
            if (p_obj->m_type == "Couple")
                p_obj->couple().set_required_DoFs(p_masks);
            else
                p_obj->boundary()->set_required_DoFs(p_masks);
        }

        /// Reduces the force and optional tangent in the saved assembly layout.
        c10::IValue couple_response(const Fields &p_obj, const std::vector<int64_t> &p_offsets,
                                    const std::vector<Tensor> &p_rgc, const Tensor &p_residual,
                                    const std::optional<Tensor> &p_indices,
                                    const std::optional<Tensor> &p_values, bool p_only_force)
        {
            auto result = p_obj->couple(p_offsets).modify_R_K(p_rgc, p_residual, p_indices, p_values, p_only_force);
            if (p_only_force)
                return std::get<0>(std::move(result));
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

        /// Updates an existing CPU DoF mask, including writable NumPy views supplied by a caller.
        void mark_components(Tensor p_mask, const std::optional<Tensor> &p_rows,
                             const std::optional<std::vector<int64_t>> &p_axes, bool p_enabled)
        {
            const auto options = p_mask.options().dtype(at::kLong);
            if (p_rows && p_axes)
                p_mask.index_put_({p_rows->to(options).flatten().unsqueeze(1), at::tensor(*p_axes, options)}, p_enabled);
            else if (p_rows)
                p_mask.index_put_({p_rows->to(options).flatten()}, p_enabled);
            else if (p_axes)
                p_mask.index_put_({at::tensor(*p_axes, options)}, p_enabled);
            else
                p_mask.fill_(p_enabled);
        }
    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("mark_components(Tensor(a!) mask, Tensor? rows, int[]? axes, bool enabled) -> ()", &mark_components);
    }

} // namespace torchfea
