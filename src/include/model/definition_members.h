#pragma once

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
        Assembly,
        BaseElement,
        BaseLoad,
        BaseObj,
        BodyForce,
        BoundaryCondition,
        BoundaryConditionRP,
        ConcentrateForce,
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
        Pressure,
        ReferencePoint,
        StaticImplicitSolver,
        Yeoh,
        Surfaces,
        Count
    };

    /// An editable value distinguishes a missing attribute from an explicitly cleared one.
    template <class T> struct DefinitionMember
    {
        std::optional<T> m_value;
        bool m_initialized = false;

        /// Returns the current value, including None for a cleared attribute.
        c10::IValue get() const
        {
            TORCH_CHECK_INDEX(m_initialized, "Uninitialized definition attribute");
            return m_value ? c10::IValue(*m_value) : c10::IValue{};
        }

        /// Validates the replacement before publishing it. Tensor transfers retain autograd history.
        void set(c10::IValue p_value)
        {
            if (p_value.isTensor() && !p_value.toTensor().is_cpu())
                p_value = p_value.toTensor().cpu();
            if (p_value.isNone())
                m_value.reset();
            else if constexpr (std::is_same_v<T, c10::IValue>)
                m_value = std::move(p_value);
            else if constexpr (std::is_same_v<T, double>)
                m_value = p_value.toScalar().toDouble();
            else
                m_value = p_value.to<T>();
            m_initialized = true;
        }
    };

    using IndexTables = c10::Dict<std::string, at::Tensor>;
    using FaceSelection = c10::List<std::tuple<at::Tensor, int64_t>>;
    using FaceTables = c10::Dict<std::string, FaceSelection>;
    using SurfaceConnectivity = c10::Dict<std::string, c10::List<at::Tensor>>;

    /// Editable object properties.
    struct ObjectMembers
    {
        DefinitionMember<bool> m_enabled;
        DefinitionMember<int64_t> m_index_start;
        DefinitionMember<c10::IValue> m_rgc_requirements;
        DefinitionMember<int64_t> m_rgc_index;
    };

    /// Editable assembly properties.
    struct AssemblyMembers
    {
        DefinitionMember<at::Tensor> m_initial_coordinates;
        DefinitionMember<at::Tensor> m_mass_matrix_indices;
        DefinitionMember<at::Tensor> m_mass_matrix_values;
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
        DefinitionMember<bool> m_initialized;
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
        DefinitionMember<int64_t> m_load_index;
        DefinitionMember<std::string> m_surface_set;
        DefinitionMember<int64_t> m_rp_index;
    };

    /// Editable body force properties.
    struct BodyForceMembers
    {
        DefinitionMember<std::string> m_instance_name;
        DefinitionMember<std::string> m_element_name;
        DefinitionMember<at::Tensor> m_pd_u_indices;
        DefinitionMember<at::Tensor> m_pd_u_values;
        DefinitionMember<c10::intrusive_ptr<DefinitionFields>> m_element;
    };

    /// Editable selection properties.
    struct SelectionMembers
    {
        DefinitionMember<std::string> m_instance_name;
        DefinitionMember<int64_t> m_instance_rgc_index;
        DefinitionMember<std::string> m_set_nodes_name;
        DefinitionMember<std::string> m_rp_name;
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

    class DefinitionMembers : private MemberGroup<ObjectMembers>,
                              private MemberGroup<AssemblyMembers>,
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
                              private MemberGroup<SelectionMembers>,
                              private MemberGroup<BoundaryMembers>,
                              private MemberGroup<CoupleMembers>,
                              private MemberGroup<SolverMembers>,
                              private MemberGroup<DynamicSolverMembers>
    {
      public:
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
