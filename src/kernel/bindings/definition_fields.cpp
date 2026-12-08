#include "bindings/definition_fields.h"
#include "bindings/definition_initialization.h"
#include "model/loads/base.h"
#include "model/mesh_operations.h"
#include <algorithm>
#include <array>
#include <functional>

namespace torchfea
{
    namespace
    {
        /// Reflects a declared member for archive traversal and the user-defined field API.
        struct ReflectedMember
        {
            std::function<bool(const DefinitionMembers &)> m_is_initialized;
            std::function<c10::IValue(const DefinitionMembers &)> m_read;
            std::function<void(DefinitionMembers &, c10::IValue)> m_write;
        };

        /// Adapts one statically declared member to the name-based extension interface.
        /// @return Accessors for initialization state, reads and writes.
        template <auto Member> ReflectedMember reflect()
        {
            return {[](const DefinitionMembers &p_members) { return p_members.initialized(Member); },
                    [](const DefinitionMembers &p_members) { return p_members.read(Member); },
                    [](DefinitionMembers &p_members, c10::IValue p_value) {
                        p_members.write(Member, std::move(p_value));
                    }};
        }

        const std::map<std::string, ReflectedMember> declared_members{
            {"set_nodes", reflect<&MeshSetsMembers::m_set_nodes>()},
            {"set_elements", reflect<&MeshSetsMembers::m_set_elements>()},
            {"material_element_indices", reflect<&MeshSetsMembers::m_material_element_indices>()},
            {"_surface_dict", reflect<&SurfaceMembers::m_surface_dict>()},
            {"_connectivity", reflect<&SurfaceMembers::m_connectivity>()},

            {"E", reflect<&MaterialMembers::m_e>()},
            {"Jm", reflect<&MaterialMembers::m_jm>()},
            {"N", reflect<&MaterialMembers::m_n>()},
            {"_RGC_index", reflect<ObjectMembers::m_RGC_index>()},
            {"_RGC_requirements", reflect<ObjectMembers::m_RGC_requirements>()},
            {"_constraint_index", reflect<&BoundaryMembers::m_constraint_index>()},
            {"_continuation_factor", reflect<&LoadMembers::m_continuation_factor>()},
            {"_couple_index", reflect<&CoupleMembers::m_couple_index>()},
            {"_dNW", reflect<&ElementMembers::m_d_nw>()},
            {"_density", reflect<&ElementMembers::m_density>()},
            {"_element_name", reflect<&BodyForceMembers::m_element_name>()},
            {"_elems", reflect<&ElementMembers::m_connectivity>()},
            {"_elems_index", reflect<&ElementMembers::m_elems_index>()},
            {"_indexNodes", reflect<&CoupleMembers::m_node_indices>()},
            {"_index_matrix_coalesce", reflect<&AssemblyIndicesMembers::m_index_matrix_coalesce>()},
            {"_index_start", reflect<ObjectMembers::m_index_start>()},
            {"_indices_force", reflect<&AssemblyIndicesMembers::m_indices_force>()},
            {"_indices_matrix", reflect<&AssemblyIndicesMembers::m_indices_matrix>()},
            {"_instance_RGC_index", reflect<&SelectionMembers::m_instance_rgc_index>()},
            {"_instance_name", reflect<&BodyForceMembers::m_instance_name>()},
            {"_kappa", reflect<&MaterialMembers::m_neo_hookean_kappa>()},
            {"_mu", reflect<&MaterialMembers::m_neo_hookean_mu>()},
            {"_node_lookup", reflect<&CoupleMembers::m_node_lookup>()},
            {"_parameter_storage", reflect<&LoadMembers::m_parameter_storage>()},
            {"_ref_location", reflect<&CoupleMembers::m_ref_location>()},
            {"_rotation", reflect<&InstanceMembers::m_rotation>()},
            {"_rp_index", reflect<&CoupleMembers::m_reference_index>()},
            {"_translation", reflect<&InstanceMembers::m_translation>()},
            {"alpha", reflect<&MaterialMembers::m_alpha>()},
            {"c01", reflect<&MaterialMembers::m_c01>()},
            {"c1", reflect<&MaterialMembers::m_c1>()},
            {"c10", reflect<&MaterialMembers::m_c10>()},
            {"c2", reflect<&MaterialMembers::m_c2>()},
            {"c3", reflect<&MaterialMembers::m_c3>()},
            {"cutback_factor", reflect<&SolverMembers::m_cutback_factor>()},
            {"device", reflect<&SolverMembers::m_device>()},
            {"elems", reflect<&PartMembers::m_elems>()},
            {"enabled", reflect<ObjectMembers::m_enabled>()},
            {"exterior_surface", reflect<&PartMembers::m_exterior_surface>()},
            {"gaussian_weight", reflect<&ElementMembers::m_gaussian_weight>()},
            {"growth_factor", reflect<&SolverMembers::m_growth_factor>()},
            {"indexDoF", reflect<&BoundaryMembers::m_dof_indices>()},
            {"index_nodes", reflect<&BoundaryMembers::m_index_nodes>()},
            {"initial_increment", reflect<&SolverMembers::m_initial_increment>()},
            {"instance_name", reflect<&SelectionMembers::m_instance_name>()},
            {"kappa", reflect<&MaterialMembers::m_kappa>()},
            {"lambda_", reflect<&MaterialMembers::m_lambda>()},
            {"materials", reflect<&ElementMembers::m_materials>()},
            {"maximum_cutbacks", reflect<&SolverMembers::m_maximum_cutbacks>()},
            {"maximum_increment", reflect<&SolverMembers::m_maximum_increment>()},
            {"maximum_iteration", reflect<&SolverMembers::m_maximum_iteration>()},
            {"mid_pt_idxmap_torch", reflect<&PartMembers::m_mid_pt_idxmap_torch>()},
            {"minimum_increment", reflect<&SolverMembers::m_minimum_increment>()},
            {"mu", reflect<&MaterialMembers::m_mu>()},
            {"node", reflect<&ReferencePointMembers::m_node>()},
            {"nodes", reflect<&PartMembers::m_nodes>()},
            {"nu", reflect<&MaterialMembers::m_nu>()},
            {"obj_name", reflect<&PenaltyDoFMembers::m_object_name>()},
            {"obj_type", reflect<&PenaltyDoFMembers::m_object_type>()},
            {"s", reflect<&PenaltyDoFMembers::m_local_dof>()},
            {"part", reflect<&InstanceMembers::m_part>()},
            {"part_name", reflect<&InstanceMembers::m_part_name>()},
            {"rotation_matrix", reflect<&InstanceMembers::m_rotation_matrix>()},
            {"rp_name", reflect<&SelectionMembers::m_rp_name>()},
            {"rp_name2", reflect<&SelectionMembers::m_second_rp_name>()},
            {"set_nodes_name", reflect<&SelectionMembers::m_set_nodes_name>()},
            {"shape_function_d0_gaussian", reflect<&ElementMembers::m_shape_function_d0_gaussian>()},
            {"shape_function_d1_gaussian", reflect<&ElementMembers::m_shape_function_d1_gaussian>()},
            {"shape_function_d2_gaussian", reflect<&ElementMembers::m_shape_function_d2_gaussian>()},
            {"surface_set", reflect<&LoadMembers::m_surface_set>()},
            {"surfaces", reflect<&PartMembers::m_surfaces>()},
            {"tol_error", reflect<&SolverMembers::m_tol_error>()},
            {"type", reflect<&MaterialMembers::m_type>()},
        };
    }

    Serializable::Fields DefinitionFields::_serialize() const
    {
        Fields fields;
        for (const auto &name : this->names())
            fields.emplace(name, this->get(name));
        return fields;
    }

    DefinitionFields::DefinitionFields(std::string p_type)
    {
        using Class = DefinitionClass;
        static const std::map<std::string_view, std::vector<Class>> interfaces{
            {"ArrudaBoyce", {Class::ArrudaBoyce, Class::MaterialsBase}},
            {"BaseBoundary", {Class::BaseObj}},
            {"BaseConstraint", {Class::BaseObj}},
            {"BaseElement", {Class::BaseElement}},
            {"BaseLoad", {Class::BaseLoad, Class::BaseObj}},
            {"BaseObj", {Class::BaseObj}},
            {"BodyForce", {Class::BodyForce, Class::ContinuousLoad, Class::BaseLoad, Class::BaseObj}},
            {"Boundary_Condition", {Class::BoundaryCondition, Class::BaseObj}},
            {"Boundary_Condition_RP", {Class::BoundaryConditionRP, Class::BaseObj}},
            {"C3D10", {Class::Element3D, Class::BaseElement}},
            {"C3D15", {Class::Element3D, Class::BaseElement}},
            {"C3D20", {Class::Element3D, Class::BaseElement}},
            {"C3D4", {Class::Element3D, Class::BaseElement}},
            {"C3D6", {Class::Element3D, Class::BaseElement}},
            {"C3D8", {Class::Element3D, Class::BaseElement}},
            {"Concentrate_Force",
             {Class::ConcentrateForce, Class::ContinuousLoad, Class::BaseLoad, Class::BaseObj}},
            {"Contact", {Class::Contact, Class::BaseLoad, Class::BaseObj}},
            {"ContactSelf", {Class::ContactSelf, Class::BaseLoad, Class::BaseObj}},
            {"ContinuousLoad", {Class::ContinuousLoad, Class::BaseLoad, Class::BaseObj}},
            {"Couple", {Class::Couple, Class::BaseObj}},
            {"Element_3D", {Class::Element3D, Class::BaseElement}},
            {"Gent", {Class::Gent, Class::MaterialsBase}},
            {"Instance", {Class::Instance, Class::BaseObj}},
            {"LinearElastic", {Class::LinearElastic, Class::MaterialsBase}},
            {"Materials_Base", {Class::MaterialsBase}},
            {"Moment", {Class::Moment, Class::ContinuousLoad, Class::BaseLoad, Class::BaseObj}},
            {"MooneyRivlin", {Class::MooneyRivlin, Class::MaterialsBase}},
            {"NeoHookean", {Class::NeoHookean, Class::MaterialsBase}},
            {"NeoHookeanLnJ", {Class::NeoHookean, Class::MaterialsBase}},
            {"Ogden", {Class::Ogden, Class::MaterialsBase}},
            {"Part", {Class::Part}},
            {"Pressure", {Class::Pressure, Class::ContinuousLoad, Class::BaseLoad, Class::BaseObj}},
            {"Penalty_DoF", {Class::PenaltyDoF, Class::ContinuousLoad, Class::BaseLoad, Class::BaseObj}},
            {"ReferencePoint", {Class::ReferencePoint, Class::BaseObj}},
            {"SingleDoFJoint", {Class::SingleDoFJoint, Class::BaseLoad, Class::BaseObj}},
            {"SphericalJoint", {Class::SphericalJoint, Class::BaseLoad, Class::BaseObj}},
            {"Spring_RP_RP", {Class::SpringRpRp, Class::BaseLoad, Class::BaseObj}},
            {"Spring_RP_Point", {Class::SpringRpPoint, Class::BaseLoad, Class::BaseObj}},
            {"StaticImplicitSolver", {Class::StaticImplicitSolver}},
            {"Yeoh", {Class::Yeoh, Class::MaterialsBase}},
            {"_InvariantHyperelastic", {Class::MaterialsBase}},
            {"_Surfaces", {Class::Surfaces}},
        };
        // A host-defined subclass supplies its base-first archive tag.
        size_t start = 0;
        while (true)
        {
            const auto stop = p_type.find('.', start);
            const auto component = std::string_view(p_type).substr(start, stop - start);
            if (const auto found = interfaces.find(component); found != interfaces.end())
                for (const auto base : found->second)
                    this->m_classes.set(static_cast<size_t>(base));
            if (stop == std::string::npos)
            {
                this->m_type = component;
                break;
            }
            start = stop + 1;
        }
    }

    c10::intrusive_ptr<DefinitionFields> DefinitionFields::copy() const
    {
        std::lock_guard lock(this->m_mutex);
        auto result = c10::make_intrusive<DefinitionFields>(this->m_type);
        for (const auto &[name, value] : this->m_fields)
            result->m_fields.emplace(name, value.isGenericDict() ? c10::IValue(value.toGenericDict().copy())
                                                                 : value);
        result->m_classes = this->m_classes;
        result->m_members = this->m_members;
        result->m_members.detach_table(&MeshSetsMembers::m_set_nodes);
        result->m_members.detach_table(&MeshSetsMembers::m_set_elements);
        result->m_members.detach_table(&MeshSetsMembers::m_material_element_indices);
        result->m_members.detach_table(&SurfaceMembers::m_surface_dict);
        result->m_members.detach_table(&SurfaceMembers::m_connectivity);

        result->m_midpoints_initialized = this->m_midpoints_initialized;
        result->m_midpoints = this->m_midpoints;
        return result;
    }

    int64_t DefinitionFields::identity() const
    {
        return reinterpret_cast<intptr_t>(this);
    }

    std::vector<std::string> DefinitionFields::names() const
    {
        std::lock_guard lock(this->m_mutex);
        std::vector<std::string> names;
        for (const auto &[name, value] : this->m_fields)
            names.push_back(name);
        for (const auto &[name, member] : declared_members)
            if (member.m_is_initialized(this->m_members))
                names.push_back(name);
        if (this->m_midpoints_initialized && !this->m_fields.contains("mid_pt_idxmap"))
            names.emplace_back("mid_pt_idxmap");
        std::sort(names.begin(), names.end());
        return names;
    }

    c10::IValue DefinitionFields::get(const std::string &p_name) const
    {
        std::lock_guard lock(this->m_mutex);
        const auto member = declared_members.find(p_name);
        if (p_name == "mid_pt_idxmap" && this->m_midpoints_initialized && !this->m_fields.contains(p_name))
            return {};
        return member == declared_members.end() ? this->m_fields.at(p_name) : member->second.m_read(this->m_members);
    }

    void DefinitionFields::set(const std::string &p_name, c10::IValue p_value)
    {
        std::lock_guard lock(this->m_mutex);
        if (const auto member = declared_members.find(p_name); member != declared_members.end())
        {
            member->second.m_write(this->m_members, std::move(p_value));
            return;
        }
        if (p_value.isTensor() && !p_value.toTensor().device().is_cpu())
            p_value = p_value.toTensor().cpu();
        this->m_fields.insert_or_assign(p_name, std::move(p_value));
    }

    void DefinitionFields::reset_base_obj()
    {
        std::lock_guard lock(this->m_mutex);
        this->m_members.reset_base_obj();
    }

    void DefinitionFields::set_RGC_index(int64_t p_index)
    {
        std::lock_guard lock(this->m_mutex);
        this->m_members.base_obj().set_RGC_index(p_index);
    }

    void DefinitionFields::initialize_object(const Assembly &p_assembly)
    {
        std::lock_guard lock(this->m_mutex);
        this->m_members.base_obj().initialize(p_assembly);
    }

    std::optional<LoadKind> DefinitionFields::load_kind() const
    {
        using Class = DefinitionClass;
        using Kind = LoadKind;
        constexpr std::array kinds{std::pair{Class::Pressure, Kind::pressure},
                                   std::pair{Class::BodyForce, Kind::body_force},
                                   std::pair{Class::ConcentrateForce, Kind::concentrated_force},
                                   std::pair{Class::Moment, Kind::moment},
                                   std::pair{Class::PenaltyDoF, Kind::penalty_dof},
                                   std::pair{Class::SpringRpRp, Kind::spring_rp_rp},
                                   std::pair{Class::SpringRpPoint, Kind::spring_rp_point},
                                   std::pair{Class::SingleDoFJoint, Kind::single_dof_joint},
                                   std::pair{Class::SphericalJoint, Kind::spherical_joint},
                                   std::pair{Class::Contact, Kind::contact},
                                   std::pair{Class::ContactSelf, Kind::contact_self}};
        for (const auto &[type, kind] : kinds)
            if (this->supports(type))
                return kind;
        return std::nullopt;
    }

    Tensor DefinitionFields::load_parameters() const
    {
        const auto values = this->read(&LoadMembers::m_parameter_storage).toTensor();
        return this->supports(DefinitionClass::Pressure) ? values.reshape({}) : values;
    }

    void DefinitionFields::set_load_parameters(const c10::IValue &p_parameters)
    {
        auto values = numeric_tensor(p_parameters, at::kDouble);
        if (const auto kind = this->load_kind())
        {
            const auto count = static_cast<int64_t>(load_parameter_count(*kind));
            TORCH_CHECK_VALUE(values.numel() == count, "Invalid parameter count for ", this->m_type, ": expected ", count);
            values = values.reshape({count});
        }
        this->write(&LoadMembers::m_parameter_storage, std::move(values));
    }

    c10::intrusive_ptr<DefinitionRegistry> DefinitionFields::children(const std::string &p_name) const
    {
        std::lock_guard lock(this->m_mutex);
        return declared_members.at(p_name).m_read(this->m_members).toCustomClass<DefinitionRegistry>();
    }

    void DefinitionFields::set_children(const std::string &p_name,
                                        c10::intrusive_ptr<DefinitionRegistry> p_children)
    {
        std::lock_guard lock(this->m_mutex);
        declared_members.at(p_name).m_write(this->m_members, std::move(p_children));
    }

    std::tuple<std::vector<std::string>, std::vector<std::optional<Tensor>>> DefinitionFields::
        material_contributions() const
    {
        std::vector<std::string> names;
        std::vector<std::optional<Tensor>> rows;
        const bool whole = this->index_names(&MeshSetsMembers::m_material_element_indices).empty();
        for (const auto &name :
             this->read(&ElementMembers::m_materials).toCustomClass<DefinitionRegistry>()->names())
        {
            std::optional<Tensor> indices;
            if (!whole)
            {
                indices =
                    this->index_set(&MeshSetsMembers::m_material_element_indices, name).to(at::kLong).reshape({-1});
                if (!indices->numel())
                    continue;
            }
            names.push_back(name);
            rows.push_back(std::move(indices));
        }
        return {names, rows};
    }

    void DefinitionFields::set_indices(const std::string &p_name, std::vector<int64_t> p_values)
    {
        this->set(p_name, std::move(p_values));
    }

    void DefinitionFields::set_tables(const std::string &p_name, c10::Dict<std::string, at::Tensor> p_tables)
    {
        this->set(p_name, std::move(p_tables));
    }

    std::vector<std::string> DefinitionFields::table_names(const std::string &p_name) const
    {
        std::lock_guard lock(this->m_mutex);
        const auto slot = declared_members.find(p_name);
        const auto tables =
            slot == declared_members.end() ? this->m_fields.at(p_name) : slot->second.m_read(this->m_members);
        std::vector<std::string> names;
        for (const auto &entry : tables.toGenericDict())
            names.push_back(entry.key().toStringRef());
        return names;
    }

    at::Tensor DefinitionFields::table(const std::string &p_name, const std::string &p_key) const
    {
        std::lock_guard lock(this->m_mutex);
        const auto slot = declared_members.find(p_name);
        return (slot == declared_members.end() ? this->m_fields.at(p_name) : slot->second.m_read(this->m_members))
            .toGenericDict()
            .at(p_key)
            .toTensor();
    }

    void DefinitionFields::set_table(const std::string &p_name, const std::string &p_key, at::Tensor p_rows)
    {
        std::lock_guard lock(this->m_mutex);
        const auto slot = declared_members.find(p_name);
        (slot == declared_members.end() ? this->m_fields.at(p_name) : slot->second.m_read(this->m_members))
            .toGenericDict()
            .insert_or_assign(p_key, std::move(p_rows));
    }

    void DefinitionFields::erase_table(const std::string &p_name, const std::string &p_key)
    {
        std::lock_guard lock(this->m_mutex);
        const auto slot = declared_members.find(p_name);
        TORCH_CHECK_INDEX(
            (slot == declared_members.end() ? this->m_fields.at(p_name) : slot->second.m_read(this->m_members))
                    .toGenericDict()
                    .erase(p_key) != 0,
            "Unknown index set: ", p_key);
        if (p_name == "_surface_dict" && this->m_members.field(&SurfaceMembers::m_connectivity).m_value.has_value())
            (void)this->m_members.field(&SurfaceMembers::m_connectivity).m_value->erase(p_key);
    }

    std::vector<std::string> DefinitionFields::index_names(IndexMember p_member) const
    {
        std::lock_guard lock(this->m_mutex);
        std::vector<std::string> names;
        for (const auto &entry : this->m_members.field(p_member).m_value.value())
            names.push_back(entry.key());
        return names;
    }

    at::Tensor DefinitionFields::index_set(IndexMember p_member, const std::string &p_key) const
    {
        std::lock_guard lock(this->m_mutex);
        return this->m_members.field(p_member).m_value.value().at(p_key);
    }

    void DefinitionFields::set_index_set(IndexMember p_member, const std::string &p_key, at::Tensor p_rows)
    {
        std::lock_guard lock(this->m_mutex);
        this->m_members.field(p_member).m_value.value().insert_or_assign(p_key, p_rows.cpu());
    }

    void DefinitionFields::erase_index_set(IndexMember p_member, const std::string &p_key)
    {
        std::lock_guard lock(this->m_mutex);
        TORCH_CHECK_INDEX(this->m_members.field(p_member).m_value.value().erase(p_key),
                          "Unknown index set: ", p_key);
    }

    std::vector<std::string> DefinitionFields::face_names() const
    {
        std::lock_guard lock(this->m_mutex);
        std::vector<std::string> names;
        for (const auto &entry : this->m_members.field(&SurfaceMembers::m_surface_dict).m_value.value())
            names.push_back(entry.key());
        return names;
    }

    DefinitionFields::FaceSelection DefinitionFields::faces(const std::string &p_key) const
    {
        std::lock_guard lock(this->m_mutex);
        return this->m_members.field(&SurfaceMembers::m_surface_dict)
            .get()
            .toGenericDict()
            .at(p_key)
            .to<FaceSelection>();
    }

    void DefinitionFields::set_faces(c10::Dict<std::string, FaceSelection> p_faces)
    {
        this->write(&SurfaceMembers::m_surface_dict, std::move(p_faces));
    }

    void DefinitionFields::set_face(const std::string &p_key, FaceSelection p_faces)
    {
        std::lock_guard lock(this->m_mutex);
        this->m_members.field(&SurfaceMembers::m_surface_dict)
            .get()
            .toGenericDict()
            .insert_or_assign(p_key, std::move(p_faces));
        if (this->m_members.field(&SurfaceMembers::m_connectivity).m_value.has_value())
            (void)this->m_members.field(&SurfaceMembers::m_connectivity).m_value->erase(p_key);
    }

    void DefinitionFields::erase_face(const std::string &p_key)
    {
        std::lock_guard lock(this->m_mutex);
        TORCH_CHECK_INDEX(this->m_members.field(&SurfaceMembers::m_surface_dict).m_value.value().erase(p_key),
                          "Unknown surface: ", p_key);
        if (this->m_members.field(&SurfaceMembers::m_connectivity).m_value)
            (void)this->m_members.field(&SurfaceMembers::m_connectivity).m_value->erase(p_key);
    }

    void DefinitionFields::set_connectivity(Connectivity p_cells)
    {
        this->write(&SurfaceMembers::m_connectivity, std::move(p_cells));
    }

    void DefinitionFields::append_connectivity(const std::string &p_key, const Tensor &p_cells)
    {
        std::lock_guard lock(this->m_mutex);
        if (!this->m_members.field(&SurfaceMembers::m_connectivity).m_value)
            this->m_members.edit(&SurfaceMembers::m_connectivity).set(Connectivity{});
        auto cells = *this->m_members.field(&SurfaceMembers::m_connectivity).m_value;
        if (!cells.contains(p_key))
            cells.insert(p_key, c10::List<Tensor>{});
        cells.at(p_key).push_back(p_cells);
    }

    std::vector<Tensor> DefinitionFields::named_surface(const std::string &p_key) const
    {
        const auto surfaces = this->read(&PartMembers::m_surfaces).toCustomClass<DefinitionFields>();
        {
            std::lock_guard lock(surfaces->m_mutex);
            const auto &found = surfaces->m_members.field(&SurfaceMembers::m_connectivity).m_value;
            if (found)
            {
                const auto &cells = *found;
                if (cells.contains(p_key))
                    return cells.at(p_key).vec();
            }
        }
        std::vector<Tensor> labels;
        std::vector<int64_t> sides;
        for (const auto &[rows, side] : surfaces->faces(p_key).vec())
        {
            labels.push_back(rows);
            sides.push_back(side);
        }
        return this->surface_cells(labels, sides);
    }

    std::vector<Tensor> DefinitionFields::surface_cells(const std::vector<Tensor> &p_labels,
                                                        const std::vector<int64_t> &p_sides) const
    {
        TORCH_CHECK_VALUE(p_labels.size() == p_sides.size(), "Expected one side for each element selection");
        const auto blocks = this->read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
        const auto names = blocks->names();
        std::vector<Tensor> faces;
        for (size_t i = 0; i < p_sides.size(); ++i)
            for (const auto &name : names)
            {
                const auto block = blocks->get(name);
                const auto rows = select_faces(block->read(&ElementMembers::m_connectivity).toTensor(),
                                               block->read(&ElementMembers::m_elems_index).toTensor(),
                                               p_labels[i], block->m_type, p_sides[i]);
                if (rows.size(0))
                    faces.push_back(rows);
            }
        TORCH_CHECK_VALUE(!faces.empty(), "Surface not found in the model.");
        return faces.size() == 1 ? faces : merge_surface_cells(faces);
    }

    std::vector<DefinitionFields::Edge> DefinitionFields::midpoint_keys() const
    {
        std::lock_guard lock(this->m_mutex);
        std::vector<Edge> result;
        for (const auto &[edge, midpoint] : this->m_midpoints)
            result.push_back(edge);
        return result;
    }

    std::optional<int64_t> DefinitionFields::midpoint(Edge p_edge) const
    {
        std::lock_guard lock(this->m_mutex);
        const auto found = this->m_midpoints.find(p_edge);
        return found == this->m_midpoints.end() ? std::nullopt : std::optional<int64_t>(found->second);
    }

    void DefinitionFields::set_midpoints(const at::Tensor &p_rows)
    {
        const auto rows = p_rows.to(at::kCPU, at::kLong).contiguous();
        TORCH_CHECK_VALUE(rows.dim() == 2 && rows.size(1) == 3,
                          "Expected midpoint rows [start, end, midpoint]");
        const auto values = rows.accessor<int64_t, 2>();
        std::map<Edge, int64_t> edges;
        for (int64_t index = 0; index < rows.size(0); ++index)
            edges[{values[index][0], values[index][1]}] = values[index][2];
        std::lock_guard lock(this->m_mutex);
        this->m_midpoints = std::move(edges);
        this->m_midpoints_initialized = true;
    }

    void DefinitionFields::set_midpoint(Edge p_edge, const std::optional<int64_t> &p_node)
    {
        std::lock_guard lock(this->m_mutex);
        if (p_node)
            this->m_midpoints.insert_or_assign(p_edge, *p_node);
        else
            TORCH_CHECK_INDEX(this->m_midpoints.erase(p_edge), "Unknown midpoint edge");
    }

    std::tuple<std::string, Tensor, Tensor> DefinitionFields::merge_blocks(
        const std::vector<std::string> &p_names) const
    {
        TORCH_CHECK_VALUE(!p_names.empty(), "At least one element block is required");
        const auto blocks = this->read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
        std::vector<Tensor> labels, cells;
        std::string type;
        for (const auto &name : p_names)
        {
            TORCH_CHECK_VALUE(blocks->contains(name), "Element '", name, "' not found in the model");
            const auto block = blocks->get(name);
            TORCH_CHECK_VALUE(type.empty() || block->m_type == type,
                              "All merged element blocks must have the same type");
            type = block->m_type;
            labels.push_back(block->read(&ElementMembers::m_elems_index).toTensor());
            cells.push_back(block->read(&ElementMembers::m_connectivity).toTensor());
        }
        return {type, at::cat(labels), at::cat(cells)};
    }

    std::tuple<Tensor, std::vector<std::string>, std::vector<Tensor>, Tensor, std::vector<Tensor>>
    DefinitionFields::elevate_blocks(const std::vector<std::string> &p_names,
                                     const std::vector<std::string> &p_new_names,
                                     const std::vector<std::string> &p_sets) const
    {
        TORCH_CHECK_VALUE(p_names.size() == p_new_names.size(),
                          "Both element name lists must have the same length");
        TORCH_CHECK_VALUE(std::set<std::string>(p_names.begin(), p_names.end()).size() == p_names.size(),
                          "A block can only be converted once per call.");
        TORCH_CHECK_VALUE(std::set<std::string>(p_new_names.begin(), p_new_names.end()).size() ==
                              p_names.size(),
                          "new_element_name_list contains duplicate names.");
        const auto blocks = this->read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
        std::vector<std::string> types;
        std::vector<Tensor> cells, sets;
        for (size_t i = 0; i < p_names.size(); ++i)
        {
            TORCH_CHECK_VALUE(blocks->contains(p_names[i]), "Element '", p_names[i],
                              "' not found in the model.");
            TORCH_CHECK_VALUE(p_names[i] == p_new_names[i] || !blocks->contains(p_new_names[i]),
                              "New element name '", p_new_names[i], "' already exists in the model.");
            const auto block = blocks->get(p_names[i]);
            types.push_back(block->m_type);
            cells.push_back(block->read(&ElementMembers::m_connectivity).toTensor());
        }
        for (const auto &name : p_sets)
            sets.push_back(this->index_set(&MeshSetsMembers::m_set_nodes, name));
        return quadratic_mesh(this->read(&PartMembers::m_nodes).toTensor(), types, cells, sets);
    }

    std::vector<std::string> DefinitionRegistry::names() const
    {
        std::lock_guard lock(this->m_mutex);
        return this->m_order;
    }

    int64_t DefinitionRegistry::size() const
    {
        std::lock_guard lock(this->m_mutex);
        return static_cast<int64_t>(this->m_order.size());
    }

    bool DefinitionRegistry::contains(const std::string &p_name) const
    {
        std::lock_guard lock(this->m_mutex);
        return this->m_objects.contains(p_name);
    }

    c10::intrusive_ptr<DefinitionFields> DefinitionRegistry::get(const std::string &p_name) const
    {
        std::lock_guard lock(this->m_mutex);
        return this->m_objects.at(p_name);
    }

    std::map<std::string, c10::intrusive_ptr<DefinitionFields>> DefinitionRegistry::entries() const
    {
        std::lock_guard lock(this->m_mutex);
        return this->m_objects;
    }

    void DefinitionRegistry::sort()
    {
        std::lock_guard lock(this->m_mutex);
        std::sort(this->m_order.begin(), this->m_order.end());
    }

    std::string DefinitionRegistry::add(const std::optional<std::string> &p_name, const std::string &p_prefix,
                                        c10::intrusive_ptr<DefinitionFields> p_fields)
    {
        std::lock_guard lock(this->m_mutex);
        size_t suffix = this->m_order.size();
        std::string name = p_name.value_or("");
        if (!p_name)
            do
                name = p_prefix + "-" + std::to_string(suffix++);
            while (this->m_objects.contains(name));
        TORCH_CHECK_VALUE(!name.empty() && !this->m_objects.contains(name),
                          "Empty or duplicate assembly object name: ", name);
        this->m_order.push_back(name);
        this->m_objects.emplace(name, std::move(p_fields));
        return name;
    }

    void DefinitionRegistry::replace(std::vector<std::string> p_names,
                                     const std::vector<c10::intrusive_ptr<DefinitionFields>> &p_fields)
    {
        TORCH_CHECK_VALUE(p_names.size() == p_fields.size(), "Each registry name requires one definition");
        decltype(this->m_objects) objects;
        for (size_t object_index = 0; object_index < p_names.size(); ++object_index)
            TORCH_CHECK_VALUE(!p_names[object_index].empty() && p_fields[object_index] &&
                                  objects.emplace(p_names[object_index], p_fields[object_index]).second,
                              "Empty or duplicate registry name: ", p_names[object_index]);
        std::lock_guard lock(this->m_mutex);
        this->m_objects.swap(objects);
        this->m_order.swap(p_names);
    }

    bool DefinitionRegistry::erase(const std::string &p_name)
    {
        std::lock_guard lock(this->m_mutex);
        const auto removed_definition = this->m_objects.at(p_name);
        this->m_objects.erase(p_name);
        std::erase(this->m_order, p_name);
        return std::none_of(this->m_objects.begin(), this->m_objects.end(),
                            [&](const auto &p_entry) { return p_entry.second == removed_definition; });
    }
} // namespace torchfea
