#pragma once

#include "bindings/definition_member.h"
#include "model/obj_base.h"
#include <torch/custom_class.h>
#include <memory>
#include <optional>

namespace torchfea
{
    class DefinitionRegistry;
    class DefinitionFields;

    /// Owners of declared model properties. A definition can implement inherited interfaces.
    enum class DefinitionClass
    {
        ArrudaBoyce,
        BaseElement,
        BaseLoad,
        BaseObj,
        BodyForce,
        BoundaryCondition,
        BoundaryConditionRP,
        ConcentrateForce,
        Contact,
        ContactSelf,
        ContinuousLoad,
        Couple,
        DynamicExplicitSolver,
        DynamicImplicitSolver,
        Element3D,
        Gent,
        Instance,
        LinearElastic,
        MaterialsBase,
        Moment,
        MooneyRivlin,
        NeoHookean,
        Ogden,
        Part,
        PenaltyDoF,
        Pressure,
        ReferencePoint,
        SingleDoFJoint,
        SphericalJoint,
        SpringRpRp,
        SpringRpPoint,
        StaticImplicitSolver,
        Yeoh,
        Surfaces,
        Count
    };

    using IndexTables = c10::Dict<std::string, at::Tensor>;
    using FaceSelection = c10::List<std::tuple<at::Tensor, int64_t>>;
    using FaceTables = c10::Dict<std::string, FaceSelection>;
    using SurfaceConnectivity = c10::Dict<std::string, c10::List<at::Tensor>>;

    /// Exposes the BaseObj fields to the bindings' typed field selectors.
    struct ObjectMembers
    {
        static constexpr auto enabled = &BaseObj::enabled;
        static constexpr auto _index_start = &BaseObj::_index_start;
        static constexpr auto _RGC_requirements = &BaseObj::_RGC_requirements;
        static constexpr auto _RGC_index = &BaseObj::_RGC_index;
    };

    /// Editable part properties.
    struct PartMembers
    {
        DefinitionMember<at::Tensor> m_nodes;
        DefinitionMember<std::string> m_exterior_surface;
        DefinitionMember<at::Tensor> m_mass_matrix_indices;
        DefinitionMember<at::Tensor> m_mass_matrix_values;
        DefinitionMember<at::Tensor> m_mid_pt_idxmap_torch;
        DefinitionMember<c10::intrusive_ptr<DefinitionFields>> m_surfaces;
        DefinitionMember<c10::intrusive_ptr<DefinitionRegistry>> m_elems;
    };

    /// Editable mesh sets properties.
    struct MeshSetsMembers
    {
        DefinitionMember<IndexTables> m_set_nodes;
        DefinitionMember<IndexTables> m_set_elements;
        DefinitionMember<IndexTables> m_material_element_indices;
    };

    /// Editable surface properties.
    struct SurfaceMembers
    {
        DefinitionMember<FaceTables> m_surface_dict;
        DefinitionMember<SurfaceConnectivity> m_connectivity;
    };

    /// Editable instance properties.
    struct InstanceMembers
    {
        DefinitionMember<std::string> m_part_name;
        DefinitionMember<at::Tensor> m_translation;
        DefinitionMember<at::Tensor> m_rotation;
        DefinitionMember<at::Tensor> m_rotation_matrix;
        DefinitionMember<c10::intrusive_ptr<DefinitionFields>> m_part;
    };

    /// Editable reference point properties.
    struct ReferencePointMembers
    {
        DefinitionMember<at::Tensor> m_node;
    };

    /// Editable element properties.
    struct ElementMembers
    {
        DefinitionMember<at::Tensor> m_connectivity;
        DefinitionMember<at::Tensor> m_elems_index;
        DefinitionMember<c10::IValue> m_density;
        DefinitionMember<at::Tensor> m_gaussian_weight;
        DefinitionMember<c10::intrusive_ptr<DefinitionRegistry>> m_materials;
        DefinitionMember<at::Tensor> m_d_nw;
        DefinitionMember<at::Tensor> m_shape_function_d0_gaussian;
        DefinitionMember<at::Tensor> m_shape_function_d1_gaussian;
        DefinitionMember<at::Tensor> m_shape_function_d2_gaussian;
    };

    /// Editable assembly indices properties.
    struct AssemblyIndicesMembers
    {
        DefinitionMember<at::Tensor> m_indices_force;
        DefinitionMember<at::Tensor> m_indices_matrix;
        DefinitionMember<at::Tensor> m_index_matrix_coalesce;
    };

    /// Editable material properties.
    struct MaterialMembers
    {
        DefinitionMember<at::Tensor> m_mu;
        DefinitionMember<at::Tensor> m_n;
        DefinitionMember<at::Tensor> m_kappa;
        DefinitionMember<at::Tensor> m_jm;
        DefinitionMember<at::Tensor> m_e;
        DefinitionMember<at::Tensor> m_nu;
        DefinitionMember<at::Tensor> m_lambda;
        DefinitionMember<int64_t> m_type;
        DefinitionMember<at::Tensor> m_c10;
        DefinitionMember<at::Tensor> m_c01;
        DefinitionMember<c10::IValue> m_neo_hookean_mu;
        DefinitionMember<c10::IValue> m_neo_hookean_kappa;
        DefinitionMember<at::Tensor> m_alpha;
        DefinitionMember<at::Tensor> m_c1;
        DefinitionMember<at::Tensor> m_c2;
        DefinitionMember<at::Tensor> m_c3;
    };

    /// Editable load properties.
    struct LoadMembers
    {
        DefinitionMember<at::Tensor> m_parameter_storage;
        DefinitionMember<c10::IValue> m_continuation_factor;
        DefinitionMember<std::string> m_surface_set;
    };

    /// Editable body force properties.
    struct BodyForceMembers
    {
        DefinitionMember<std::string> m_instance_name;
        DefinitionMember<std::string> m_element_name;
    };

    /// Stores the editable target of a scalar coordinate penalty.
    struct PenaltyDoFMembers
    {
        DefinitionMember<std::string> m_object_name;
        DefinitionMember<std::string> m_object_type;
        DefinitionMember<int64_t> m_local_dof;
    };

    /// Editable selection properties.
    struct SelectionMembers
    {
        DefinitionMember<std::string> m_instance_name;
        DefinitionMember<int64_t> m_instance_rgc_index;
        DefinitionMember<std::string> m_set_nodes_name;
        DefinitionMember<std::string> m_rp_name;
        DefinitionMember<std::string> m_second_rp_name;
    };

    /// Editable boundary properties.
    struct BoundaryMembers
    {
        DefinitionMember<int64_t> m_constraint_index;
        DefinitionMember<at::Tensor> m_index_nodes;
        DefinitionMember<c10::IValue> m_dof_indices;
    };

    /// Editable couple properties.
    struct CoupleMembers
    {
        DefinitionMember<int64_t> m_couple_index;
        DefinitionMember<int64_t> m_reference_index;
        DefinitionMember<at::Tensor> m_node_indices;
        DefinitionMember<at::Tensor> m_node_lookup;
        DefinitionMember<at::Tensor> m_ref_location;
    };

    /// Editable solver properties.
    struct SolverMembers
    {
        DefinitionMember<int64_t> m_maximum_iteration;
        DefinitionMember<double> m_tol_error;
        DefinitionMember<double> m_initial_increment;
        DefinitionMember<double> m_maximum_increment;
        DefinitionMember<double> m_minimum_increment;
        DefinitionMember<int64_t> m_maximum_cutbacks;
        DefinitionMember<double> m_cutback_factor;
        DefinitionMember<double> m_growth_factor;
        DefinitionMember<std::string> m_device;
    };

    /// Editable dynamic solver properties.
    struct DynamicSolverMembers
    {
        DefinitionMember<double> m_time_end;
        DefinitionMember<double> m_time_per_storage;
        DefinitionMember<double> m_next_storage_time;
        DefinitionMember<double> m_delta_t;
        DefinitionMember<at::Tensor> m_gc;
        DefinitionMember<double> m_beta;
        DefinitionMember<double> m_gamma;
    };

    /// Allocates state only for the families of properties present on an editable object.
    /// Copying a group preserves tensor handles and independently owns its editable slots.
    template <class Group> struct MemberGroup
    {
        std::unique_ptr<Group> m_values;

        /// Transfers the prepared group when a constructor commits.
        MemberGroup &operator=(MemberGroup &&) noexcept = default;

        /// Copies the allocated property group, including explicit None values.
        MemberGroup &operator=(const MemberGroup &p_source)
        {
            m_values = p_source.m_values ? std::make_unique<Group>(*p_source.m_values) : nullptr;
            return *this;
        }
    };

    class DefinitionMembers : private MemberGroup<BaseObj>,
                              private MemberGroup<PartMembers>,
                              private MemberGroup<MeshSetsMembers>,
                              private MemberGroup<SurfaceMembers>,
                              private MemberGroup<InstanceMembers>,
                              private MemberGroup<ReferencePointMembers>,
                              private MemberGroup<ElementMembers>,
                              private MemberGroup<AssemblyIndicesMembers>,
                              private MemberGroup<MaterialMembers>,
                              private MemberGroup<LoadMembers>,
                              private MemberGroup<BodyForceMembers>,
                              private MemberGroup<PenaltyDoFMembers>,
                              private MemberGroup<SelectionMembers>,
                              private MemberGroup<BoundaryMembers>,
                              private MemberGroup<CoupleMembers>,
                              private MemberGroup<SolverMembers>,
                              private MemberGroup<DynamicSolverMembers>
    {
        enum class ShapeForm { list, scalar, tuple };
        ShapeForm m_shape_form = ShapeForm::list; ///< Presentation of RGC dimensions through the binding.

      public:
        /// Returns the common state of a registered model object.
        /// @return Base object owning the activation and redundant-coordinate fields.
        BaseObj &base_obj()
        {
            auto &group = static_cast<MemberGroup<BaseObj> &>(*this).m_values;
            if (!group)
                group = std::make_unique<BaseObj>();
            return *group;
        }

        /// Restores the model object's default values and the binding's default shape representation.
        void reset_base_obj()
        {
            base_obj() = BaseObj{};
            m_shape_form = ShapeForm::list;
        }

        /// Returns a typed domain field, retaining explicitly cleared values.
        /// @param[in] p_member Field declared by BaseObj.
        /// @return Native value of the selected field.
        template <class T> const std::optional<T> &object_field(std::optional<T> BaseObj::*p_member) const
        {
            const auto &group = static_cast<const MemberGroup<BaseObj> &>(*this).m_values;
            TORCH_CHECK_INDEX(group, "Uninitialized definition attribute");
            return (*group).*p_member;
        }

        /// Replaces a typed domain field without boxing it into an IValue.
        /// @param[in] p_member Field declared by BaseObj.
        /// @param[in] p_value Value to store, or an empty optional to clear it.
        template <class T> void set_object_field(std::optional<T> BaseObj::*p_member, std::optional<T> p_value)
        {
            base_obj().*p_member = std::move(p_value);
            if constexpr (std::is_same_v<T, std::vector<int64_t>>)
                m_shape_form = ShapeForm::list;
        }

        /// Reports whether an editable definition declares the selected typed domain field.
        /// @return True after the common object state has been allocated.
        template <class T> bool initialized(std::optional<T> BaseObj::*) const
        {
            return static_cast<bool>(static_cast<const MemberGroup<BaseObj> &>(*this).m_values);
        }

        /// Reports whether the selected binding field was written or explicitly cleared.
        /// @param[in] p_member Slot in an editable binding property group.
        /// @return True if the slot has been initialized.
        template <class T, class Group> bool initialized(DefinitionMember<T> Group::*p_member) const
        {
            return field(p_member).m_initialized;
        }

        /// Boxes a domain field while preserving the authored representation of an RGC shape.
        /// @param[in] p_member Field declared by BaseObj.
        /// @return Value represented using the binding's argument types.
        template <class T> c10::IValue read(std::optional<T> BaseObj::*p_member) const
        {
            const auto &value = object_field(p_member);
            if (!value)
                return {};
            if constexpr (std::is_same_v<T, std::vector<int64_t>>)
            {
                if (m_shape_form == ShapeForm::scalar)
                    return value->front();
                if (m_shape_form == ShapeForm::tuple)
                {
                    const std::vector<c10::IValue> axes(value->begin(), value->end());
                    return c10::ivalue::Tuple::create(axes);
                }
            }
            return c10::IValue(*value);
        }

        /// Reads a field already stored by the binding.
        /// @param[in] p_member Slot in an editable binding property group.
        /// @return Value represented using the binding's argument types.
        template <class T, class Group> c10::IValue read(DefinitionMember<T> Group::*p_member) const
        {
            return field(p_member).get();
        }

        /// Converts a binding argument into a typed domain field.
        /// @param[in] p_member Field declared by BaseObj.
        /// @param[in] p_value Boxed argument from the binding.
        template <class T> void write(std::optional<T> BaseObj::*p_member, const c10::IValue &p_value)
        {
            if constexpr (std::is_same_v<T, std::vector<int64_t>>)
            {
                if (p_value.isInt())
                {
                    base_obj().*p_member = std::vector<int64_t>{p_value.toInt()};
                    m_shape_form = ShapeForm::scalar;
                    return;
                }
                if (p_value.isTuple())
                {
                    std::vector<int64_t> axes;
                    for (const auto &axis : p_value.toTupleRef().elements())
                        axes.push_back(axis.toInt());
                    base_obj().*p_member = std::move(axes);
                    m_shape_form = ShapeForm::tuple;
                    return;
                }
            }
            set_object_field(p_member, p_value.toOptional<T>());
        }

        /// Replaces a field stored by the binding.
        /// @param[in] p_member Slot in an editable binding property group.
        /// @param[in] p_value Boxed argument from the binding.
        template <class T, class Group> void write(DefinitionMember<T> Group::*p_member, c10::IValue p_value)
        {
            edit(p_member).set(std::move(p_value));
        }

        /// Returns the selected slot or an uninitialized slot for an untouched group.
        template <class T, class Group>
        const DefinitionMember<T> &field(DefinitionMember<T> Group::*p_member) const
        {
            const auto &group = static_cast<const MemberGroup<Group> &>(*this).m_values;
            static const DefinitionMember<T> missing;
            return group ? (*group).*p_member : missing;
        }

        /// Allocates the owning group on first write.
        template <class T, class Group> DefinitionMember<T> &edit(DefinitionMember<T> Group::*p_member)
        {
            auto &group = static_cast<MemberGroup<Group> &>(*this).m_values;
            if (!group)
                group = std::make_unique<Group>();
            return (*group).*p_member;
        }

        /// Makes the copied table independently editable while retaining the tensors in its rows.
        template <class T, class Group> void detach_table(DefinitionMember<T> Group::*p_member)
        {
            if (const auto &value = field(p_member).m_value)
                edit(p_member).m_value = value->copy();
        }
    };
} // namespace torchfea
