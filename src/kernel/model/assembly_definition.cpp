#include "model/assembly_definition.h"
#include "bindings/tensor_assembly.h"
#include "model/mesh_operations.h"
#include "model/loads/definition_response.h"
#include "model/assembly/mesh_builder.h"
#include "model/elements/reference_cell.h"
#include "model/assembly/reduced_coordinates.h"
#include "model/constraints/execution_plan.h"
#include "utils/rotation.h"
#include <algorithm>

namespace torchfea
{
    namespace
    {
        /// Reflects a declared member for archive traversal and the user-defined field API.
        struct ReflectedMember
        {
            bool (*initialized)(const DefinitionMembers &);
            c10::IValue (*read)(const DefinitionMembers &);
            void (*write)(DefinitionMembers &, c10::IValue);
        };

        /// Adapts one statically declared member to the name-based extension interface.
        template <auto Member> constexpr ReflectedMember reflect()
        {
            return {[](const DefinitionMembers &p_members) { return p_members.field(Member).m_initialized; },
                    [](const DefinitionMembers &p_members) { return p_members.field(Member).get(); },
                    [](DefinitionMembers &p_members, c10::IValue p_value) {
                        p_members.edit(Member).set(std::move(p_value));
                    }};
        }

        const std::map<std::string, ReflectedMember> declared_members{
            {"set_nodes", reflect<&MeshSetsMembers::m_set_nodes>()},
            {"set_elements", reflect<&MeshSetsMembers::m_set_elements>()},
            {"material_element_indices", reflect<&MeshSetsMembers::m_material_element_indices>()},
            {"_surface_dict", reflect<&SurfaceMembers::m_surface_dict>()},
            {"_connectivity", reflect<&SurfaceMembers::m_connectivity>()},

            {"E", reflect<&MaterialMembers::m_e>()},
            {"GC", reflect<&DynamicSolverMembers::m_gc>()},
            {"Jm", reflect<&MaterialMembers::m_jm>()},
            {"N", reflect<&MaterialMembers::m_n>()},
            {"_RGC_index", reflect<&ObjectMembers::m_rgc_index>()},
            {"_RGC_requirements", reflect<&ObjectMembers::m_rgc_requirements>()},
            {"_beta", reflect<&DynamicSolverMembers::m_beta>()},
            {"_constraint_index", reflect<&BoundaryMembers::m_constraint_index>()},
            {"_continuation_factor", reflect<&LoadMembers::m_continuation_factor>()},
            {"_couple_index", reflect<&CoupleMembers::m_couple_index>()},
            {"_dNW", reflect<&ElementMembers::m_d_nw>()},
            {"_deltaT", reflect<&DynamicSolverMembers::m_delta_t>()},
            {"_density", reflect<&ElementMembers::m_density>()},
            {"_element", reflect<&BodyForceMembers::m_element>()},
            {"_element_name", reflect<&BodyForceMembers::m_element_name>()},
            {"_elems", reflect<&ElementMembers::m_connectivity>()},
            {"_elems_index", reflect<&ElementMembers::m_elems_index>()},
            {"_gamma", reflect<&DynamicSolverMembers::m_gamma>()},
            {"_indexNodes", reflect<&CoupleMembers::m_node_indices>()},
            {"_index_matrix_coalesce", reflect<&AssemblyIndicesMembers::m_index_matrix_coalesce>()},
            {"_index_start", reflect<&ObjectMembers::m_index_start>()},
            {"_indices_force", reflect<&AssemblyIndicesMembers::m_indices_force>()},
            {"_indices_matrix", reflect<&AssemblyIndicesMembers::m_indices_matrix>()},
            {"_initial_coordinates", reflect<&AssemblyMembers::m_initial_coordinates>()},
            {"_initialized", reflect<&SurfaceMembers::m_initialized>()},
            {"_instance_RGC_index", reflect<&SelectionMembers::m_instance_rgc_index>()},
            {"_instance_name", reflect<&BodyForceMembers::m_instance_name>()},
            {"_kappa", reflect<&MaterialMembers::m_neo_hookean_kappa>()},
            {"_load_index", reflect<&LoadMembers::m_load_index>()},
            {"_mass_matrix_indices", reflect<&AssemblyMembers::m_mass_matrix_indices>()},
            {"_mass_matrix_values", reflect<&AssemblyMembers::m_mass_matrix_values>()},
            {"_mu", reflect<&MaterialMembers::m_neo_hookean_mu>()},
            {"_next_storage_time", reflect<&DynamicSolverMembers::m_next_storage_time>()},
            {"_node_lookup", reflect<&CoupleMembers::m_node_lookup>()},
            {"_parameter_storage", reflect<&LoadMembers::m_parameter_storage>()},
            {"_pdU_indices", reflect<&BodyForceMembers::m_pd_u_indices>()},
            {"_pdU_values", reflect<&BodyForceMembers::m_pd_u_values>()},
            {"_ref_location", reflect<&CoupleMembers::m_ref_location>()},
            {"_rotation", reflect<&InstanceMembers::m_rotation>()},
            {"_rp_index", reflect<&CoupleMembers::m_reference_index>()},
            {"_time_end", reflect<&DynamicSolverMembers::m_time_end>()},
            {"_time_per_storage", reflect<&DynamicSolverMembers::m_time_per_storage>()},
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
            {"enabled", reflect<&ObjectMembers::m_enabled>()},
            {"exterior_surface", reflect<&PartMembers::m_exterior_surface>()},
            {"gaussian_weight", reflect<&ElementMembers::m_gaussian_weight>()},
            {"growth_factor", reflect<&SolverMembers::m_growth_factor>()},
            {"indexDoF", reflect<&BoundaryMembers::m_dof_indices>()},
            {"index_nodes", reflect<&BoundaryMembers::m_index_nodes>()},
            {"initial_increment", reflect<&SolverMembers::m_initial_increment>()},
            {"instance_name", reflect<&SelectionMembers::m_instance_name>()},
            {"kappa", reflect<&MaterialMembers::m_kappa>()},
            {"lambda_", reflect<&MaterialMembers::m_lambda>()},
            {"mass_matrix_indices", reflect<&PartMembers::m_mass_matrix_indices>()},
            {"mass_matrix_values", reflect<&PartMembers::m_mass_matrix_values>()},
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
            {"part", reflect<&InstanceMembers::m_part>()},
            {"part_name", reflect<&InstanceMembers::m_part_name>()},
            {"rotation_matrix", reflect<&InstanceMembers::m_rotation_matrix>()},
            {"rp_index", reflect<&LoadMembers::m_rp_index>()},
            {"rp_name", reflect<&SelectionMembers::m_rp_name>()},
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

    DefinitionFields::DefinitionFields(std::string p_type)
    {
        using Class = DefinitionClass;
        static const std::map<std::string_view, std::vector<Class>> interfaces{
            {"ArrudaBoyce", {Class::ArrudaBoyce, Class::MaterialsBase}},
            {"Assembly", {Class::Assembly}},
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
            {"ContinuousLoad", {Class::ContinuousLoad, Class::BaseLoad, Class::BaseObj}},
            {"Couple", {Class::Couple, Class::BaseObj}},
            {"DynamicExplicitSolver", {Class::DynamicExplicitSolver}},
            {"DynamicImplicitSolver", {Class::DynamicImplicitSolver}},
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
            {"ReferencePoint", {Class::ReferencePoint, Class::BaseObj}},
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
                    m_classes.set(static_cast<size_t>(base));
            if (stop == std::string::npos)
            {
                m_type = component;
                break;
            }
            start = stop + 1;
        }
    }

    void DefinitionFields::set_indices(const std::string &p_name, std::vector<int64_t> p_values)
    {
        set(p_name, std::move(p_values));
    }
    void DefinitionFields::set_tables(const std::string &p_name, c10::Dict<std::string, at::Tensor> p_tables)
    {
        set(p_name, std::move(p_tables));
    }
    void DefinitionFields::set_faces(c10::Dict<std::string, FaceSelection> p_faces)
    {
        write(&SurfaceMembers::m_surface_dict, std::move(p_faces));
    }
    DefinitionFields::FaceSelection DefinitionFields::faces(const std::string &p_key) const
    {
        std::lock_guard lock(m_mutex);
        return m_members.field(&SurfaceMembers::m_surface_dict)
            .get()
            .toGenericDict()
            .at(p_key)
            .to<FaceSelection>();
    }
    void DefinitionFields::set_face(const std::string &p_key, FaceSelection p_faces)
    {
        std::lock_guard lock(m_mutex);
        m_members.field(&SurfaceMembers::m_surface_dict)
            .get()
            .toGenericDict()
            .insert_or_assign(p_key, std::move(p_faces));
        if (m_members.field(&SurfaceMembers::m_connectivity).m_value.has_value())
            (void)m_members.field(&SurfaceMembers::m_connectivity).m_value->erase(p_key);
    }
    void DefinitionFields::set_connectivity(Connectivity p_cells)
    {
        write(&SurfaceMembers::m_connectivity, std::move(p_cells));
    }
    void DefinitionFields::append_connectivity(const std::string &p_key, const Tensor &p_cells)
    {
        std::lock_guard lock(m_mutex);
        if (!m_members.field(&SurfaceMembers::m_connectivity).m_value)
            m_members.edit(&SurfaceMembers::m_connectivity).set(Connectivity{});
        auto cells = *m_members.field(&SurfaceMembers::m_connectivity).m_value;
        if (!cells.contains(p_key))
            cells.insert(p_key, c10::List<Tensor>{});
        cells.at(p_key).push_back(p_cells);
    }
    std::vector<Tensor> DefinitionFields::named_surface(const std::string &p_key) const
    {
        const auto surfaces = read(&PartMembers::m_surfaces).toCustomClass<DefinitionFields>();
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
        return surface_cells(labels, sides);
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
        std::lock_guard lock(m_mutex);
        m_midpoints = std::move(edges);
        m_midpoints_initialized = true;
    }
    std::vector<DefinitionFields::Edge> DefinitionFields::midpoint_keys() const
    {
        std::lock_guard lock(m_mutex);
        std::vector<Edge> result;
        for (const auto &[edge, midpoint] : m_midpoints)
            result.push_back(edge);
        return result;
    }
    std::optional<int64_t> DefinitionFields::midpoint(Edge p_edge) const
    {
        std::lock_guard lock(m_mutex);
        const auto found = m_midpoints.find(p_edge);
        return found == m_midpoints.end() ? std::nullopt : std::optional<int64_t>(found->second);
    }
    void DefinitionFields::set_midpoint(Edge p_edge, const std::optional<int64_t> &p_node)
    {
        std::lock_guard lock(m_mutex);
        if (p_node)
            m_midpoints.insert_or_assign(p_edge, *p_node);
        else
            TORCH_CHECK_INDEX(m_midpoints.erase(p_edge), "Unknown midpoint edge");
    }
    std::vector<std::string> DefinitionFields::index_names(IndexMember p_member) const
    {
        std::lock_guard lock(m_mutex);
        std::vector<std::string> names;
        for (const auto &entry : m_members.field(p_member).m_value.value())
            names.push_back(entry.key());
        return names;
    }
    at::Tensor DefinitionFields::index_set(IndexMember p_member, const std::string &p_key) const
    {
        std::lock_guard lock(m_mutex);
        return m_members.field(p_member).m_value.value().at(p_key);
    }
    void DefinitionFields::set_index_set(IndexMember p_member, const std::string &p_key, at::Tensor p_rows)
    {
        std::lock_guard lock(m_mutex);
        m_members.field(p_member).m_value.value().insert_or_assign(p_key, p_rows.cpu());
    }
    void DefinitionFields::erase_index_set(IndexMember p_member, const std::string &p_key)
    {
        std::lock_guard lock(m_mutex);
        TORCH_CHECK_INDEX(m_members.field(p_member).m_value.value().erase(p_key),
                          "Unknown index set: ", p_key);
    }
    std::vector<std::string> DefinitionFields::face_names() const
    {
        std::lock_guard lock(m_mutex);
        std::vector<std::string> names;
        for (const auto &entry : m_members.field(&SurfaceMembers::m_surface_dict).m_value.value())
            names.push_back(entry.key());
        return names;
    }
    void DefinitionFields::erase_face(const std::string &p_key)
    {
        std::lock_guard lock(m_mutex);
        TORCH_CHECK_INDEX(m_members.field(&SurfaceMembers::m_surface_dict).m_value.value().erase(p_key),
                          "Unknown surface: ", p_key);
        if (m_members.field(&SurfaceMembers::m_connectivity).m_value)
            (void)m_members.field(&SurfaceMembers::m_connectivity).m_value->erase(p_key);
    }
    std::vector<std::string> DefinitionFields::table_names(const std::string &p_name) const
    {
        std::lock_guard lock(m_mutex);
        const auto slot = declared_members.find(p_name);
        const auto tables =
            slot == declared_members.end() ? m_fields.at(p_name) : slot->second.read(m_members);
        std::vector<std::string> names;
        for (const auto &entry : tables.toGenericDict())
            names.push_back(entry.key().toStringRef());
        return names;
    }
    at::Tensor DefinitionFields::table(const std::string &p_name, const std::string &p_key) const
    {
        std::lock_guard lock(m_mutex);
        const auto slot = declared_members.find(p_name);
        return (slot == declared_members.end() ? m_fields.at(p_name) : slot->second.read(m_members))
            .toGenericDict()
            .at(p_key)
            .toTensor();
    }
    void DefinitionFields::set_table(const std::string &p_name, const std::string &p_key, at::Tensor p_rows)
    {
        std::lock_guard lock(m_mutex);
        const auto slot = declared_members.find(p_name);
        (slot == declared_members.end() ? m_fields.at(p_name) : slot->second.read(m_members))
            .toGenericDict()
            .insert_or_assign(p_key, std::move(p_rows));
    }
    void DefinitionFields::erase_table(const std::string &p_name, const std::string &p_key)
    {
        std::lock_guard lock(m_mutex);
        const auto slot = declared_members.find(p_name);
        TORCH_CHECK_INDEX(
            (slot == declared_members.end() ? m_fields.at(p_name) : slot->second.read(m_members))
                    .toGenericDict()
                    .erase(p_key) != 0,
            "Unknown index set: ", p_key);
        if (p_name == "_surface_dict" && m_members.field(&SurfaceMembers::m_connectivity).m_value.has_value())
            (void)m_members.field(&SurfaceMembers::m_connectivity).m_value->erase(p_key);
    }
    c10::intrusive_ptr<DefinitionRegistry> DefinitionFields::children(const std::string &p_name) const
    {
        std::lock_guard lock(m_mutex);
        return declared_members.at(p_name).read(m_members).toCustomClass<DefinitionRegistry>();
    }
    void DefinitionFields::set_children(const std::string &p_name,
                                        c10::intrusive_ptr<DefinitionRegistry> p_children)
    {
        std::lock_guard lock(m_mutex);
        declared_members.at(p_name).write(m_members, std::move(p_children));
    }
    std::tuple<std::vector<std::string>, std::vector<std::optional<Tensor>>> DefinitionFields::
        material_contributions() const
    {
        std::vector<std::string> names;
        std::vector<std::optional<Tensor>> rows;
        const bool whole = index_names(&MeshSetsMembers::m_material_element_indices).empty();
        for (const auto &name :
             read(&ElementMembers::m_materials).toCustomClass<DefinitionRegistry>()->names())
        {
            std::optional<Tensor> indices;
            if (!whole)
            {
                indices =
                    index_set(&MeshSetsMembers::m_material_element_indices, name).to(at::kLong).reshape({-1});
                if (!indices->numel())
                    continue;
            }
            names.push_back(name);
            rows.push_back(std::move(indices));
        }
        return {names, rows};
    }

    namespace
    {
        /// Copies constitutive parameters while retaining their design-variable gradient edges.
        void apply_block(Assembly &p_assembly, const std::string &p_key, const DefinitionFields &p_block)
        {
            auto &regions = p_assembly.m_material_overrides[p_key];
            regions.clear();
            const auto materials =
                p_block.read(&ElementMembers::m_materials).toCustomClass<DefinitionRegistry>();
            const bool whole = p_block.index_names(&MeshSetsMembers::m_material_element_indices).empty();
            const auto count = p_block.read(&ElementMembers::m_connectivity).toTensor().size(0);
            for (const auto &name : materials->names())
            {
                const auto mat = materials->get(name);
                MaterialRegion region;
                region.m_name = name;
                region.m_law = mat->m_type;
                region.m_whole_block = whole;
                if (!whole)
                {
                    const auto rows = p_block.index_set(&MeshSetsMembers::m_material_element_indices, name)
                                          .to(at::kLong)
                                          .contiguous();
                    TORCH_CHECK_VALUE(rows.dim() == 1, "Invalid material region rows");
                    for (const auto row : std::span(rows.const_data_ptr<int64_t>(), rows.numel()))
                    {
                        TORCH_CHECK_VALUE(row >= 0 && row < count, "Invalid material region index");
                        region.m_rows.push_back(row);
                    }
                }
                for (const auto &parameter : material_parameters(*mat))
                    region.m_parameters.push_back(parameter.clone());
                regions.push_back(std::move(region));
            }
        }
    }
    int64_t AssemblyDefinition::material_snapshot(int64_t p_id) const
    {
        Assembly assembly = *get_tensor_assembly(p_id);
        for (const auto &[name, instance] : this->instances()->entries())
        {
            const auto part = this->parts()->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
            for (const auto &[key, block] :
                 part->read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>()->entries())
                apply_block(assembly, assembly.m_instance.m_part->table_name(name, key), *block);
        }
        return share_tensor_assembly(assembly);
    }

    std::tuple<std::string, Tensor, Tensor> DefinitionFields::merge_blocks(
        const std::vector<std::string> &p_names) const
    {
        TORCH_CHECK_VALUE(!p_names.empty(), "At least one element block is required");
        const auto blocks = read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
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
        const auto blocks = read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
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
            sets.push_back(index_set(&MeshSetsMembers::m_set_nodes, name));
        return quadratic_mesh(read(&PartMembers::m_nodes).toTensor(), types, cells, sets);
    }

    std::vector<Tensor> DefinitionFields::surface_cells(const std::vector<Tensor> &p_labels,
                                                        const std::vector<int64_t> &p_sides) const
    {
        TORCH_CHECK_VALUE(p_labels.size() == p_sides.size(), "Expected one side for each element selection");
        const auto blocks = read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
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

    std::vector<std::string> DefinitionFields::names() const
    {
        std::lock_guard lock(m_mutex);
        std::vector<std::string> names;
        for (const auto &[name, value] : m_fields)
            names.push_back(name);
        for (const auto &[name, member] : declared_members)
            if (member.initialized(m_members))
                names.push_back(name);
        if (m_midpoints_initialized && !m_fields.contains("mid_pt_idxmap"))
            names.emplace_back("mid_pt_idxmap");
        std::sort(names.begin(), names.end());
        return names;
    }
    c10::IValue DefinitionFields::get(const std::string &p_name) const
    {
        std::lock_guard lock(m_mutex);
        const auto member = declared_members.find(p_name);
        if (p_name == "mid_pt_idxmap" && m_midpoints_initialized && !m_fields.contains(p_name))
            return {};
        return member == declared_members.end() ? m_fields.at(p_name) : member->second.read(m_members);
    }
    void DefinitionFields::set(const std::string &p_name, c10::IValue p_value)
    {
        std::lock_guard lock(m_mutex);
        if (const auto member = declared_members.find(p_name); member != declared_members.end())
        {
            member->second.write(m_members, std::move(p_value));
            return;
        }
        if (p_value.isTensor() && !p_value.toTensor().device().is_cpu())
            p_value = p_value.toTensor().cpu();
        m_fields.insert_or_assign(p_name, std::move(p_value));
    }
    c10::intrusive_ptr<DefinitionFields> DefinitionFields::copy() const
    {
        std::lock_guard lock(m_mutex);
        auto result = c10::make_intrusive<DefinitionFields>(m_type);
        for (const auto &[name, value] : m_fields)
            result->m_fields.emplace(name, value.isGenericDict() ? c10::IValue(value.toGenericDict().copy())
                                                                 : value);
        result->m_classes = m_classes;
        result->m_members = m_members;
        result->m_members.detach_table(&MeshSetsMembers::m_set_nodes);
        result->m_members.detach_table(&MeshSetsMembers::m_set_elements);
        result->m_members.detach_table(&MeshSetsMembers::m_material_element_indices);
        result->m_members.detach_table(&SurfaceMembers::m_surface_dict);
        result->m_members.detach_table(&SurfaceMembers::m_connectivity);

        result->m_midpoints_initialized = m_midpoints_initialized;
        result->m_midpoints = m_midpoints;
        return result;
    }
    int64_t DefinitionFields::identity() const
    {
        return reinterpret_cast<intptr_t>(this);
    }

    std::vector<std::string> DefinitionRegistry::names() const
    {
        std::lock_guard lock(m_mutex);
        return m_order;
    }
    int64_t DefinitionRegistry::size() const
    {
        std::lock_guard lock(m_mutex);
        return static_cast<int64_t>(m_order.size());
    }
    std::string DefinitionRegistry::name_at(int64_t p_index) const
    {
        std::lock_guard lock(m_mutex);
        return m_order.at(p_index);
    }
    std::map<std::string, c10::intrusive_ptr<DefinitionFields>> DefinitionRegistry::entries() const
    {
        std::lock_guard lock(m_mutex);
        return m_objects;
    }
    int64_t DefinitionRegistry::index_of(const std::string &p_name) const
    {
        std::lock_guard lock(m_mutex);
        const auto it = std::find(m_order.begin(), m_order.end(), p_name);
        TORCH_CHECK_VALUE(it != m_order.end(), "Unknown assembly object: ", p_name);
        return it - m_order.begin();
    }
    bool DefinitionRegistry::contains(const std::string &p_name) const
    {
        std::lock_guard lock(m_mutex);
        return m_objects.contains(p_name);
    }
    c10::intrusive_ptr<DefinitionFields> DefinitionRegistry::get(const std::string &p_name) const
    {
        std::lock_guard lock(m_mutex);
        return m_objects.at(p_name);
    }
    std::string DefinitionRegistry::add(const std::optional<std::string> &p_name, const std::string &p_prefix,
                                        c10::intrusive_ptr<DefinitionFields> p_fields)
    {
        std::lock_guard lock(m_mutex);
        size_t suffix = m_order.size();
        std::string name = p_name.value_or("");
        if (!p_name)
            do
                name = p_prefix + "-" + std::to_string(suffix++);
            while (m_objects.contains(name));
        TORCH_CHECK_VALUE(!name.empty() && !m_objects.contains(name),
                          "Empty or duplicate assembly object name: ", name);
        m_order.push_back(name);
        m_objects.emplace(name, std::move(p_fields));
        return name;
    }
    void DefinitionRegistry::replace(std::vector<std::string> p_names,
                                     const std::vector<c10::intrusive_ptr<DefinitionFields>> &p_fields)
    {
        TORCH_CHECK_VALUE(p_names.size() == p_fields.size(), "Each registry name requires one definition");
        decltype(m_objects) objects;
        for (size_t i = 0; i < p_names.size(); ++i)
            TORCH_CHECK_VALUE(!p_names[i].empty() && p_fields[i] &&
                                  objects.emplace(p_names[i], p_fields[i]).second,
                              "Empty or duplicate registry name: ", p_names[i]);
        std::lock_guard lock(m_mutex);
        m_objects.swap(objects);
        m_order.swap(p_names);
    }

    bool DefinitionRegistry::erase(const std::string &p_name)
    {
        std::lock_guard lock(m_mutex);
        const auto obj = m_objects.at(p_name);
        m_objects.erase(p_name);
        std::erase(m_order, p_name);
        return std::none_of(m_objects.begin(), m_objects.end(),
                            [&](const auto &entry) { return entry.second == obj; });
    }

    c10::intrusive_ptr<DefinitionRegistry> AssemblyDefinition::registry(const std::string &p_kind) const
    {
        if (p_kind == "part")
            return this->parts();
        if (p_kind == "instance")
            return this->instances();
        if (p_kind == "load")
            return this->loads();
        if (p_kind == "boundary")
            return this->boundaries();
        if (p_kind == "constraint")
            return this->constraints();
        if (p_kind == "rp")
            return this->reference_points();
        TORCH_CHECK_VALUE(false, "Unknown assembly namespace: ", p_kind);
    }
    std::string AssemblyDefinition::resolve(const std::string &p_kind, const std::string &p_name) const
    {
        if (p_kind != "auto")
        {
            TORCH_CHECK_VALUE(registry(p_kind)->contains(p_name), "Unknown ", p_kind, " object: ", p_name);
            return p_kind;
        }
        std::string match;
        for (const auto kind : {"boundary", "constraint", "instance", "load", "rp"})
            if (registry(kind)->contains(p_name))
            {
                TORCH_CHECK_VALUE(match.empty(), "Ambiguous object name: ", p_name);
                match = kind;
            }
        TORCH_CHECK_VALUE(!match.empty(), "Unknown assembly object: ", p_name);
        return match;
    }

    namespace
    {
        /// Older archives represent an unspecified activation flag with None.
        bool enabled(const DefinitionFields &p_fields)
        {
            const auto flag = p_fields.read(&ObjectMembers::m_enabled);
            return !flag.isBool() || flag.toBool();
        }

        /// Converts a scalar, tuple or list of coordinate dimensions or selected axes.
        std::vector<int64_t> indices(const c10::IValue &p_value)
        {
            if (p_value.isInt())
                return {p_value.toInt()};
            if (p_value.isIntList())
                return p_value.toIntVector();
            std::vector<int64_t> result;
            for (const auto &item : p_value.toTupleRef().elements())
                result.push_back(item.toInt());
            return result;
        }
    } // namespace

    namespace
    {
        /// Places a registered instance's live coordinates, retaining autograd history.
        Tensor instance_coordinates(const DefinitionFields &p_instance, const DefinitionFields &p_part)
        {
            return placed_nodes(p_part.read(&PartMembers::m_nodes).toTensor(),
                                p_instance.read(&InstanceMembers::m_rotation).toOptional<Tensor>(),
                                p_instance.read(&InstanceMembers::m_translation).toOptional<Tensor>());
        }

        /// Marshals validated local indices into the shared C and C++ mesh builder.
        void mesh_table(MeshBuilder &p_builder, size_t p_owner, const std::string &p_name,
                        const std::string &p_type, const Tensor &p_values)
        {
            if (p_values.numel())
                TORCH_CHECK_VALUE(at::isIntegralType(p_values.scalar_type(), false) &&
                                      p_values.min().item<int64_t>() >= 0 &&
                                      p_values.max().item<int64_t>() <= INT32_MAX,
                                  "Invalid node indices in ", p_name);
            if (!p_type.empty())
                TORCH_CHECK_VALUE(p_values.dim() == 2 &&
                                      p_values.size(1) ==
                                          static_cast<int64_t>(reference_cell(p_type).m_coefficients.size()),
                                  "Invalid connectivity for ", p_name);
            const auto table = p_values.to(at::TensorOptions().device(at::kCPU).dtype(at::kInt)).contiguous();
            p_builder.add_table(p_owner, p_name, p_type,
                                {table.const_data_ptr<int32_t>(), static_cast<size_t>(table.numel())});
        }
    }

    int64_t AssemblyDefinition::compile() const
    {
        MeshBuilder builder;
        const auto instances = this->instances()->entries();
        for (const auto &[name, instance] : instances)
        {
            const auto part = this->parts()->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
            const auto nodes = instance_coordinates(*instance, *part).to(at::kDouble).contiguous();
            builder.add_instance(name, {nodes.const_data_ptr<double>(), static_cast<size_t>(nodes.numel())});
        }
        std::map<std::string, std::map<std::string, std::vector<Tensor>>> surfaces;
        size_t owner = 0;
        for (const auto &[name, instance] : instances)
        {
            const auto part_name = instance->read(&InstanceMembers::m_part_name).toStringRef();
            const auto part = this->parts()->get(part_name);
            const auto blocks = part->read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
            for (const auto &key : blocks->names())
            {
                const auto block = blocks->get(key);
                mesh_table(builder, owner, key, block->m_type,
                           block->read(&ElementMembers::m_connectivity).toTensor());
            }
            for (const auto &key : part->index_names(&MeshSetsMembers::m_set_nodes))
                mesh_table(builder, owner, key, "", part->index_set(&MeshSetsMembers::m_set_nodes, key));
            auto [entry, inserted] = surfaces.try_emplace(part_name);
            if (inserted)
            {
                const auto boundary = part->read(&PartMembers::m_surfaces).toCustomClass<DefinitionFields>();
                for (const auto &key : boundary->face_names())
                    entry->second.emplace(key, part->named_surface(key));
            }
            for (const auto &[key, faces] : entry->second)
                for (const auto &face : faces)
                    mesh_table(builder, owner, key, surface_name(face.size(1)), face);
            ++owner;
        }
        Assembly assembly;
        assembly.m_instance.m_part = std::make_shared<Part>(std::move(builder).finish());
        std::map<std::string, int> references;
        for (const auto &[name, obj] : this->instances()->entries())
            if (!enabled(*obj))
                assembly.m_disabled_instances.insert(name);
        for (const auto &[name, obj] : this->reference_points()->entries())
        {
            const auto node = obj->read(&ReferencePointMembers::m_node)
                                  .toTensor()
                                  .reshape({3})
                                  .to(at::kDouble)
                                  .contiguous();
            Point location;
            std::copy_n(node.const_data_ptr<double>(), 3, location.begin());
            references[name] = assembly.add_reference_point({location, name});
        }
        for (const auto &[name, obj] : this->boundaries()->entries())
        {
            if (!enabled(*obj))
                continue;
            const bool rp = obj->m_type == "Boundary_Condition_RP";
            int axes = 0;
            for (const auto axis : indices(obj->read(&BoundaryMembers::m_dof_indices)))
            {
                TORCH_CHECK_VALUE(axis >= 0 && axis < (rp ? 6 : 3), "Invalid indexDoF");
                axes |= 1 << axis;
            }
            assembly.add_boundary(
                {rp ? "" : obj->read(&SelectionMembers::m_instance_name).toStringRef(),
                 rp ? "" : obj->read(&SelectionMembers::m_set_nodes_name).toStringRef(), name, axes,
                 rp ? references.at(obj->read(&SelectionMembers::m_rp_name).toStringRef()) : -1});
        }
        for (const auto &[name, obj] : this->constraints()->entries())
            if (enabled(*obj))
                assembly.add_constraint({obj->read(&SelectionMembers::m_instance_name).toStringRef(),
                                         obj->read(&SelectionMembers::m_set_nodes_name).toStringRef(),
                                         references.at(obj->read(&SelectionMembers::m_rp_name).toStringRef()),
                                         name});
        for (const auto &[name, obj] : this->loads()->entries())
        {
            if (!enabled(*obj))
                continue;
            Load load{.m_name = name,
                      .m_parameters =
                          obj->read(&LoadMembers::m_parameter_storage).toTensor().reshape({-1}).contiguous()};
            if (obj->m_type == "Pressure" || obj->m_type == "BodyForce")
            {
                const bool pressure = obj->m_type == "Pressure";
                load.m_kind = pressure ? LoadKind::pressure : LoadKind::body_force;
                load.m_instance = (pressure ? obj->read(&SelectionMembers::m_instance_name)
                                            : obj->read(&BodyForceMembers::m_instance_name))
                                      .toStringRef();
                load.m_set = (pressure ? obj->read(&LoadMembers::m_surface_set)
                                       : obj->read(&BodyForceMembers::m_element_name))
                                 .toStringRef();
            }
            else
            {
                TORCH_CHECK_VALUE(obj->m_type == "Concentrate_Force" || obj->m_type == "Moment",
                                  "Unsupported native load ", obj->m_type);
                load.m_kind = obj->m_type == "Moment" ? LoadKind::moment : LoadKind::concentrated_force;
                load.m_reference = references.at(obj->read(&SelectionMembers::m_rp_name).toStringRef());
            }
            assembly.add_load(std::move(load));
        }
        return share_tensor_assembly(assembly);
    }

    void AssemblyDefinition::initialize_layout()
    {
        std::vector<int64_t> offsets{0};
        std::vector<at::Tensor> fields;
        for (const auto *kind : {"instance", "rp", "load", "constraint", "boundary"})
            for (const auto &[name, obj] : registry(kind)->entries())
            {
                const auto shape = std::string_view(kind) == "instance"
                                       ? this->parts()
                                             ->get(obj->read(&InstanceMembers::m_part_name).toStringRef())
                                             ->read(&PartMembers::m_nodes)
                                             .toTensor()
                                             .sizes()
                                             .vec()
                                       : indices(obj->read(&ObjectMembers::m_rgc_requirements));
                auto field = at::zeros(shape, at::TensorOptions().device(at::kCPU).dtype(at::kDouble));
                if (std::string_view(kind) == "rp")
                    field[-1] = 1e-5;
                obj->write(&ObjectMembers::m_rgc_index, static_cast<int64_t>(fields.size()));
                obj->write(&ObjectMembers::m_index_start, offsets.back());
                offsets.push_back(offsets.back() + field.numel());
                fields.push_back(std::move(field));
            }
        m_offsets = std::move(offsets);
        m_coordinates = std::move(fields);
        for (const auto &[name, load] : loads()->entries())
            if (enabled(*load))
                initialize_load(load, *this);
    }
    at::Tensor AssemblyDefinition::nodes() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, instance] : this->instances()->entries())
        {
            const auto part = this->parts()->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
            fields.push_back(instance_coordinates(*instance, *part));
        }
        return fields.empty() ? at::empty({0, 3}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }
    std::vector<at::Tensor> AssemblyDefinition::expand(int64_t p_snapshot, const at::Tensor &p_gc) const
    {
        const auto snapshot = get_tensor_assembly(p_snapshot);
        const auto fields = ReducedCoordinates(*snapshot).redundant(p_gc, nodes());
        std::vector<int64_t> sizes;
        for (const auto &[name, instance] : this->instances()->entries())
            sizes.push_back(this->parts()
                                ->get(instance->read(&InstanceMembers::m_part_name).toStringRef())
                                ->read(&PartMembers::m_nodes)
                                .toTensor()
                                .size(0));
        auto result = fields.front().split_with_sizes(sizes);
        result.insert(result.end(), fields.begin() + 1, fields.end());
        for (const auto *kind : {"load", "constraint", "boundary"})
            for (int64_t i = 0, count = registry(kind)->size(); i < count; ++i)
                result.push_back(fields.front().new_empty({0}));
        return result;
    }
    at::Tensor AssemblyDefinition::reduce(int64_t p_snapshot, const std::vector<at::Tensor> &p_fields) const
    {
        std::vector<at::Tensor> placed;
        for (const auto &[name, obj] : this->instances()->entries())
            placed.push_back(p_fields.at(obj->read(&ObjectMembers::m_rgc_index).toInt()));
        std::vector<at::Tensor> fields{placed.empty() ? nodes() : at::cat(placed)};
        for (const auto &[name, obj] : this->reference_points()->entries())
            fields.push_back(p_fields.at(obj->read(&ObjectMembers::m_rgc_index).toInt()));
        return ReducedCoordinates(*get_tensor_assembly(p_snapshot)).reduced(fields);
    }
    void AssemblyDefinition::plan_constraints(const std::vector<std::string> &p_names,
                                              const std::vector<at::Tensor> &p_reads,
                                              const std::vector<at::Tensor> &p_writes)
    {
        std::vector<std::string> names;
        for (const auto index : constraint_order(p_names, p_reads, p_writes))
            names.push_back(p_names.at(index));
        m_constraint_names = std::move(names);
    }

    AssemblyDefinition::WorkCondition AssemblyDefinition::work_conditions() const
    {
        const auto flags = [&](const char *kind) {
            Flags result;
            for (const auto &[name, obj] : registry(kind)->entries())
                result.insert(name, obj->read(&ObjectMembers::m_enabled).toOptional<bool>());
            return result;
        };
        LoadValues values;
        for (const auto &[name, obj] : this->loads()->entries())
            values.insert(
                name, obj->read(&LoadMembers::m_parameter_storage).toTensor().detach().reshape({-1}).clone());
        return {flags("instance"), flags("load"), flags("constraint"), flags("boundary"), std::move(values)};
    }
    bool AssemblyDefinition::set_work_conditions(const WorkCondition &p_conditions)
    {
        const auto &[instances, loads, constraints, boundaries, values] = p_conditions;
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, c10::IValue>> flags;
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, at::Tensor>> parameters;
        const auto collect = [&](const char *kind, const Flags &selection) {
            const auto objects = registry(kind);
            for (const auto &item : selection)
            {
                auto obj = objects->get(item.key());
                if (obj->read(&ObjectMembers::m_enabled).toOptional<bool>() != item.value())
                    flags.emplace_back(std::move(obj), item.value());
            }
        };
        collect("instance", instances);
        collect("load", loads);
        collect("constraint", constraints);
        collect("boundary", boundaries);
        for (const auto &item : values)
            parameters.emplace_back(this->loads()->get(item.key()), item.value().reshape({-1}));
        for (auto &[object, flag] : flags)
            object->write(&ObjectMembers::m_enabled, std::move(flag));
        for (auto &[object, value] : parameters)
            object->write(&LoadMembers::m_parameter_storage, std::move(value));
        return !flags.empty();
    }
    at::Tensor AssemblyDefinition::parameters() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, obj] : this->loads()->entries())
            if (enabled(*obj))
                fields.push_back(obj->read(&LoadMembers::m_parameter_storage).toTensor().reshape({-1}));
        return fields.empty() ? at::empty({0}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }

    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        auto fields = m.class_<DefinitionFields>("DefinitionFields");
        auto objects = m.class_<DefinitionRegistry>("DefinitionRegistry");
        fields.def(torch::init<std::string>())
            .def("named_surface", &DefinitionFields::named_surface)
            .def("set_connectivity", &DefinitionFields::set_connectivity)
            .def("append_connectivity", &DefinitionFields::append_connectivity)
            .def("set_faces", &DefinitionFields::set_faces)
            .def("faces", &DefinitionFields::faces)
            .def("set_face", &DefinitionFields::set_face)
            .def("set_midpoints", &DefinitionFields::set_midpoints)
            .def("midpoint_keys", &DefinitionFields::midpoint_keys)
            .def("midpoint", &DefinitionFields::midpoint)
            .def("set_midpoint", &DefinitionFields::set_midpoint)
            .def("class_name",
                 [](const c10::intrusive_ptr<DefinitionFields> &p_fields) { return p_fields->m_type; })
            .def("set_indices", &DefinitionFields::set_indices)
            .def("names", &DefinitionFields::names)
            .def("get", &DefinitionFields::get)
            .def("set", &DefinitionFields::set)
            .def("set_tables", &DefinitionFields::set_tables)
            .def("material_contributions", &DefinitionFields::material_contributions)
            .def("merge_blocks", &DefinitionFields::merge_blocks)
            .def("elevate_blocks", &DefinitionFields::elevate_blocks)
            .def("surface_cells", &DefinitionFields::surface_cells)
            .def("table_names", &DefinitionFields::table_names)
            .def("table", &DefinitionFields::table)
            .def("set_table", &DefinitionFields::set_table)
            .def("erase_table", &DefinitionFields::erase_table)
            .def("children", &DefinitionFields::children)
            .def("set_children", &DefinitionFields::set_children)
            .def("copy_fields", &DefinitionFields::copy)
            .def("identity", &DefinitionFields::identity);
        objects.def(torch::init<>())
            .def("names", &DefinitionRegistry::names)
            .def("name_at", &DefinitionRegistry::name_at)
            .def("index_of", &DefinitionRegistry::index_of)
            .def("size", &DefinitionRegistry::size)
            .def("contains", &DefinitionRegistry::contains)
            .def("get", &DefinitionRegistry::get)
            .def("add", &DefinitionRegistry::add)
            .def("replace", &DefinitionRegistry::replace)
            .def("erase", &DefinitionRegistry::erase);
        m.class_<AssemblyDefinition>("AssemblyDefinition")
            .def(torch::init<>())
            .def("registry", &AssemblyDefinition::registry)
            .def("resolve", &AssemblyDefinition::resolve)
            .def("compile", &AssemblyDefinition::compile)
            .def("material_snapshot", &AssemblyDefinition::material_snapshot)
            .def("initialize_layout", &AssemblyDefinition::initialize_layout)
            .def("nodes", &AssemblyDefinition::nodes)
            .def("expand", &AssemblyDefinition::expand)
            .def("reduce", &AssemblyDefinition::reduce)
            .def("plan_constraints", &AssemblyDefinition::plan_constraints)
            .def("constraint_names", &AssemblyDefinition::constraint_names)
            .def("work_conditions", &AssemblyDefinition::work_conditions)
            .def("set_work_conditions", &AssemblyDefinition::set_work_conditions)
            .def("offsets", &AssemblyDefinition::offsets)
            .def("coordinates", &AssemblyDefinition::coordinates)
            .def("set_coordinates", &AssemblyDefinition::set_coordinates)
            .def("parameters", &AssemblyDefinition::parameters);
    }
} // namespace torchfea
