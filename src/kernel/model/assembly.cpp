#include "model/assembly.h"
#include "bindings/tensor_assembly.h"
#include "model/assembly/mesh_builder.h"
#include "model/assembly/reduced_coordinates.h"
#include "model/constraints/coordinate_fields.h"
#include "model/definition_initialization.h"
#include "model/elements/reference_cell.h"
#include "model/loads/load.h"
#include "utils/rotation.h"
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <set>
#include <span>
#include <unordered_map>

namespace torchfea
{
    void Assembly::apply_block_materials(AssemblySnapshot &p_snapshot, const std::string &p_block_key,
                                         const DefinitionFields &p_element_block)
    {
        auto &regions = p_snapshot.m_material_overrides[p_block_key];
        regions.clear();
        const auto materials =
            p_element_block.read(&ElementMembers::m_materials).toCustomClass<DefinitionRegistry>();
        const auto assigned_regions =
            p_element_block.index_names(&MeshSetsMembers::m_material_element_indices);
        const bool covers_whole_block = assigned_regions.empty();
        const auto element_count = p_element_block.read(&ElementMembers::m_connectivity).toTensor().size(0);
        for (const auto &material_name : materials->names())
        {
            const auto material = materials->get(material_name);
            MaterialRegion region;
            region.m_name = material_name;
            region.m_law = material->m_type;
            region.m_whole_block = covers_whole_block;
            if (!covers_whole_block)
            {
                const auto element_rows =
                    p_element_block.index_set(&MeshSetsMembers::m_material_element_indices, material_name)
                        .to(at::kLong)
                        .contiguous();
                TORCH_CHECK_VALUE(element_rows.dim() == 1, "Invalid material region rows");
                const std::span row_indices(element_rows.const_data_ptr<int64_t>(),
                                            static_cast<size_t>(element_rows.numel()));
                for (const auto element_row : row_indices)
                {
                    TORCH_CHECK_VALUE(element_row >= 0 && element_row < element_count,
                                      "Invalid material region index");
                    region.m_rows.push_back(element_row);
                }
            }
            for (const auto &parameter : material_parameters(*material))
                region.m_parameters.push_back(parameter.clone());
            regions.push_back(std::move(region));
        }
    }

    void Assembly::apply_materials(AssemblySnapshot &p_snapshot) const
    {
        for (const auto &[name, instance] : m_instances->entries())
        {
            const auto part = m_parts->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
            for (const auto &[key, block] :
                 part->read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>()->entries())
                apply_block_materials(p_snapshot, p_snapshot.m_instance.m_part->table_name(name, key), *block);
        }
    }

    c10::intrusive_ptr<DefinitionRegistry> Assembly::registry(const std::string &p_kind) const
    {
        if (p_kind == "part")
            return m_parts;
        if (p_kind == "instance")
            return m_instances;
        if (p_kind == "load")
            return m_loads;
        if (p_kind == "boundary")
            return m_boundaries;
        if (p_kind == "constraint")
            return m_constraints;
        if (p_kind == "rp")
            return m_reference_points;
        TORCH_CHECK_VALUE(false, "Unknown assembly namespace: ", p_kind);
    }
    std::string Assembly::resolve(const std::string &p_kind, const std::string &p_name) const
    {
        if (p_kind != "auto")
        {
            TORCH_CHECK_VALUE(registry(p_kind)->contains(p_name), "Unknown ", p_kind, " object: ", p_name);
            return p_kind;
        }
        std::string matching_namespace;
        for (const std::string namespace_name : {"boundary", "constraint", "instance", "load", "rp"})
            if (registry(namespace_name)->contains(p_name))
            {
                TORCH_CHECK_VALUE(matching_namespace.empty(), "Ambiguous object name: ", p_name);
                matching_namespace = namespace_name;
            }
        TORCH_CHECK_VALUE(!matching_namespace.empty(), "Unknown assembly object: ", p_name);
        return matching_namespace;
    }

    int Assembly::reference_index(const std::string &p_name) const
    {
        const auto point = m_reference_points->get(p_name);
        const auto rgc_index = point->read(&ObjectMembers::m_rgc_index).toInt();
        return static_cast<int>(rgc_index - m_instances->size());
    }

    void Assembly::place_load(AssemblySnapshot &p_snapshot, const std::string &p_name,
                              const DefinitionFields &p_definition) const
    {
        const auto kind = p_definition.load_kind();
        TORCH_CHECK_VALUE(kind, "Unsupported native load ", p_definition.m_type);
        const auto parameters = p_definition.load_parameters().reshape({-1}).contiguous();
        switch (*kind)
        {
        case LoadKind::pressure:
            p_snapshot.add_load(p_name,
                                Pressure(p_definition.read(&SelectionMembers::m_instance_name).toStringRef(),
                                         p_definition.read(&LoadMembers::m_surface_set).toStringRef(), parameters));
            break;
        case LoadKind::body_force:
            p_snapshot.add_load(p_name,
                                BodyForce(p_definition.read(&BodyForceMembers::m_instance_name).toStringRef(),
                                          p_definition.read(&BodyForceMembers::m_element_name).toStringRef(), parameters));
            break;
        case LoadKind::penalty_dof:
        {
            const auto name = p_definition.read(&PenaltyDoFMembers::m_object_name).toStringRef();
            const auto target = resolve(p_definition.read(&PenaltyDoFMembers::m_object_type).toStringRef(), name);
            TORCH_CHECK_VALUE(target == "instance" || target == "rp", "Penalty target has no coordinate block");
            const auto local_dof = p_definition.read(&PenaltyDoFMembers::m_local_dof).toInt();
            if (target == "rp")
                p_snapshot.add_load(p_name, PenaltyDoF(reference_index(name), local_dof, parameters));
            else
                p_snapshot.add_load(p_name, PenaltyDoF(name, local_dof, parameters));
            break;
        }
        case LoadKind::concentrated_force:
        case LoadKind::moment:
        case LoadKind::spring_rp_rp:
        case LoadKind::spring_rp_point:
        {
            const auto reference = reference_index(p_definition.read(&SelectionMembers::m_rp_name).toStringRef());
            if (*kind == LoadKind::concentrated_force)
                p_snapshot.add_load(p_name, ConcentrateForce(reference, parameters));
            else if (*kind == LoadKind::moment)
                p_snapshot.add_load(p_name, Moment(reference, parameters));
            else if (*kind == LoadKind::spring_rp_rp)
            {
                const auto second = reference_index(p_definition.read(&SelectionMembers::m_second_rp_name).toStringRef());
                p_snapshot.add_load(p_name, Spring(reference, second, parameters));
            }
            else
                p_snapshot.add_load(p_name, Spring(reference, parameters));
            break;
        }
        }
    }

    bool Assembly::is_enabled(const DefinitionFields &p_object)
    {
        const auto flag = p_object.read(&ObjectMembers::m_enabled);
        return !flag.isBool() || flag.toBool();
    }

    std::vector<int64_t> Assembly::index_values(const c10::IValue &p_selection)
    {
        if (p_selection.isInt())
            return {p_selection.toInt()};
        if (p_selection.isIntList())
            return p_selection.toIntVector();
        std::vector<int64_t> indices;
        for (const auto &item : p_selection.toTupleRef().elements())
            indices.push_back(item.toInt());
        return indices;
    }

    Tensor Assembly::instance_coordinates(const DefinitionFields &p_instance, const DefinitionFields &p_part)
    {
        return placed_nodes(p_part.read(&PartMembers::m_nodes).toTensor(),
                            p_instance.read(&InstanceMembers::m_rotation).toOptional<Tensor>(),
                            p_instance.read(&InstanceMembers::m_translation).toOptional<Tensor>());
    }

    void Assembly::add_mesh_table(MeshBuilder &p_mesh_builder, size_t p_instance_index,
                                  const std::string &p_table_name, const std::string &p_cell_type,
                                  const Tensor &p_node_indices)
    {
        if (p_node_indices.numel())
            TORCH_CHECK_VALUE(at::isIntegralType(p_node_indices.scalar_type(), false) &&
                                  p_node_indices.min().item<int64_t>() >= 0 &&
                                  p_node_indices.max().item<int64_t>() <= INT32_MAX,
                              "Invalid node indices in ", p_table_name);
        if (!p_cell_type.empty())
            TORCH_CHECK_VALUE(p_node_indices.dim() == 2 &&
                                  p_node_indices.size(1) ==
                                      static_cast<int64_t>(reference_cell(p_cell_type).m_coefficients.size()),
                              "Invalid connectivity for ", p_table_name);
        const auto table = p_node_indices.to(at::TensorOptions().device(at::kCPU).dtype(at::kInt)).contiguous();
        const std::span indices(table.const_data_ptr<int32_t>(), static_cast<size_t>(table.numel()));
        p_mesh_builder.add_table(p_instance_index, p_table_name, p_cell_type, indices);
    }

    int64_t Assembly::initialize()
    {
        allocate_layout();
        for (const auto &[part_name, part] : m_parts->entries())
            prepare_part(*part);
        return refresh_coordinates();
    }

    int64_t Assembly::refresh_coordinates()
    {
        if (m_offsets.empty())
            return initialize();
        link_instance_parts();
        initialize_active_objects();
        return compile();
    }

    void Assembly::link_instance_parts()
    {
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>,
                              c10::intrusive_ptr<DefinitionFields>>> bindings;
        for (const auto &[instance_name, instance] : m_instances->entries())
        {
            const auto part_name = instance->read(&InstanceMembers::m_part_name).toStringRef();
            bindings.emplace_back(instance, m_parts->get(part_name));
        }
        for (const auto &[instance, part] : bindings)
            instance->write(&InstanceMembers::m_part, part);
    }

    void Assembly::initialize_active_objects() const
    {
        std::vector<std::string> constraint_names;
        std::vector<Tensor> read_indices;
        std::vector<Tensor> write_indices;
        for (const auto &[constraint_name, constraint] : m_constraints->entries())
        {
            if (!is_enabled(*constraint))
                continue;
            initialize_condition(*constraint, *this);
            constraint_names.push_back(constraint_name);
            read_indices.push_back(couple_dofs(*constraint, m_offsets, true));
            write_indices.push_back(couple_dofs(*constraint, m_offsets, false));
        }
        for (const auto &[boundary_name, boundary] : m_boundaries->entries())
            if (is_enabled(*boundary))
                initialize_condition(*boundary, *this);
        validate_constraint_dependencies(constraint_names, read_indices, write_indices);
    }

    void Assembly::validate_constraint_dependencies(const std::vector<std::string> &p_constraint_names,
                                                    at::TensorList p_read_indices,
                                                    at::TensorList p_write_indices)
    {
        const size_t constraint_count = p_constraint_names.size();
        TORCH_CHECK_VALUE(p_read_indices.size() == constraint_count &&
                              p_write_indices.size() == constraint_count,
                          "Invalid constraint lists");
        std::unordered_map<int64_t, size_t> owners;
        for (size_t constraint_index = 0; constraint_index < constraint_count; ++constraint_index)
        {
            const auto writes = p_write_indices[constraint_index].to(at::kCPU, at::kLong).contiguous();
            const std::span dofs(writes.const_data_ptr<int64_t>(), static_cast<size_t>(writes.numel()));
            for (const int64_t dof : dofs)
            {
                const auto [owner, inserted] = owners.emplace(dof, constraint_index);
                TORCH_CHECK_VALUE(inserted || owner->second == constraint_index, "Dependent DoF ", dof,
                                  " is written by both constraints '",
                                  p_constraint_names[owner->second], "' and '",
                                  p_constraint_names[constraint_index], "'.");
            }
        }
        std::vector<std::set<size_t>> consumers(constraint_count);
        std::vector<size_t> dependency_counts(constraint_count);
        std::set<std::pair<std::string, size_t>> ready;
        for (size_t constraint_index = 0; constraint_index < constraint_count; ++constraint_index)
        {
            const auto reads = p_read_indices[constraint_index].to(at::kCPU, at::kLong).contiguous();
            const std::span dofs(reads.const_data_ptr<int64_t>(), static_cast<size_t>(reads.numel()));
            for (const int64_t dof : dofs)
            {
                const auto owner = owners.find(dof);
                if (owner != owners.end() && owner->second != constraint_index &&
                    consumers[owner->second].insert(constraint_index).second)
                    ++dependency_counts[constraint_index];
            }
            if (dependency_counts[constraint_index] == 0)
                ready.emplace(p_constraint_names[constraint_index], constraint_index);
        }
        size_t visited_count = 0;
        while (!ready.empty())
        {
            const size_t constraint_index = ready.begin()->second;
            ready.erase(ready.begin());
            ++visited_count;
            for (const size_t consumer_index : consumers[constraint_index])
                if (--dependency_counts[consumer_index] == 0)
                    ready.emplace(p_constraint_names[consumer_index], consumer_index);
        }
        TORCH_CHECK_VALUE(visited_count == constraint_count, "Kinematic constraint dependency cycle detected");
    }

    int64_t Assembly::compile()
    {
        // Place the part meshes before remapping their local index tables.
        MeshBuilder mesh_builder;
        const auto instance_definitions = m_instances->entries();
        for (const auto &[name, instance] : instance_definitions)
        {
            const auto part = m_parts->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
            const auto reference_nodes = instance_coordinates(*instance, *part).to(at::kDouble).contiguous();
            const std::span coordinates(reference_nodes.const_data_ptr<double>(),
                                        static_cast<size_t>(reference_nodes.numel()));
            mesh_builder.add_instance(name, coordinates);
        }
        std::map<std::string, std::map<std::string, std::vector<Tensor>>> part_surfaces;
        size_t instance_index = 0;
        for (const auto &[name, instance] : instance_definitions)
        {
            const auto part_name = instance->read(&InstanceMembers::m_part_name).toStringRef();
            const auto part = m_parts->get(part_name);
            const auto blocks = part->read(&PartMembers::m_elems).toCustomClass<DefinitionRegistry>();
            for (const auto &key : blocks->names())
            {
                const auto block = blocks->get(key);
                add_mesh_table(mesh_builder, instance_index, key, block->m_type,
                           block->read(&ElementMembers::m_connectivity).toTensor());
            }
            for (const auto &set_name : part->index_names(&MeshSetsMembers::m_set_nodes))
                add_mesh_table(mesh_builder, instance_index, set_name, "",
                               part->index_set(&MeshSetsMembers::m_set_nodes, set_name));
            auto [part_entry, added_part] = part_surfaces.try_emplace(part_name);
            if (added_part)
            {
                const auto boundary = part->read(&PartMembers::m_surfaces).toCustomClass<DefinitionFields>();
                for (const auto &key : boundary->face_names())
                    part_entry->second.emplace(key, part->named_surface(key));
            }
            for (const auto &[key, faces] : part_entry->second)
                for (const auto &face : faces)
                    add_mesh_table(mesh_builder, instance_index, key, surface_name(face.size(1)), face);
            ++instance_index;
        }

        // Register conditions against the placed mesh before defining independent coordinates.
        AssemblySnapshot compiled_assembly;
        compiled_assembly.m_instance.m_part = std::make_shared<Part>(std::move(mesh_builder).finish());
        std::map<std::string, int> reference_indices;
        for (const auto &[name, definition] : m_instances->entries())
            if (!is_enabled(*definition))
                compiled_assembly.m_disabled_instances.insert(name);
        for (const auto &[name, definition] : m_reference_points->entries())
        {
            const auto node = definition->read(&ReferencePointMembers::m_node)
                                  .toTensor()
                                  .reshape({3})
                                  .to(at::kDouble)
                                  .contiguous();
            Point location;
            std::ranges::copy(std::span(node.const_data_ptr<double>(), 3), location.begin());
            reference_indices[name] = compiled_assembly.add_reference_point({location, name});
        }
        for (const auto &[name, definition] : m_boundaries->entries())
        {
            if (!is_enabled(*definition))
                continue;
            const bool on_reference_point = definition->m_type == "Boundary_Condition_RP";
            int axis_mask = 0;
            for (const auto axis : index_values(definition->read(&BoundaryMembers::m_dof_indices)))
            {
                TORCH_CHECK_VALUE(axis >= 0 && axis < (on_reference_point ? 6 : 3), "Invalid indexDoF");
                axis_mask |= 1 << axis;
            }
            BoundaryDefinition boundary{.m_name = name, .m_axes = axis_mask};
            if (on_reference_point)
            {
                const auto reference_name = definition->read(&SelectionMembers::m_rp_name).toStringRef();
                boundary.m_reference = reference_indices.at(reference_name);
            }
            else
            {
                boundary.m_instance = definition->read(&SelectionMembers::m_instance_name).toStringRef();
                boundary.m_node_set = definition->read(&SelectionMembers::m_set_nodes_name).toStringRef();
            }
            compiled_assembly.add_boundary(std::move(boundary));
        }
        for (const auto &[name, definition] : m_constraints->entries())
            if (is_enabled(*definition))
            {
                const auto reference_name = definition->read(&SelectionMembers::m_rp_name).toStringRef();
                compiled_assembly.add_constraint(
                    {definition->read(&SelectionMembers::m_instance_name).toStringRef(),
                     definition->read(&SelectionMembers::m_set_nodes_name).toStringRef(),
                     reference_indices.at(reference_name), name});
            }
        for (const auto &[name, definition] : m_loads->entries())
            if (is_enabled(*definition))
                place_load(compiled_assembly, name, *definition);
        auto reduction = std::make_shared<const ReducedCoordinates>(compiled_assembly);
        const auto snapshot_id = share_tensor_assembly(compiled_assembly);
        m_snapshot = get_tensor_assembly(snapshot_id);
        m_reduction = std::move(reduction);
        return snapshot_id;
    }

    int64_t Assembly::snapshot(const std::optional<at::Tensor> &p_load_parameters) const
    {
        TORCH_CHECK_VALUE(m_snapshot, "Initialize the assembly before creating a solver snapshot");
        auto snapshot = *m_snapshot;
        const auto coordinates = nodes().detach().to(at::kDouble).contiguous();
        auto part = std::make_shared<Part>(*snapshot.m_instance.m_part);
        TORCH_CHECK_VALUE(coordinates.size(0) == static_cast<int64_t>(part->m_nodes.size()),
                          "The assembly mesh changed. Initialize the assembly again.");
        const auto coordinate_rows = coordinates.accessor<double, 2>();
        for (int64_t node_index = 0; node_index < coordinates.size(0); ++node_index)
            for (int64_t axis_index = 0; axis_index < coordinates.size(1); ++axis_index)
                part->m_nodes[node_index][axis_index] = coordinate_rows[node_index][axis_index];
        snapshot.m_instance.m_part = std::move(part);

        const auto load_values = (p_load_parameters ? *p_load_parameters : parameters()).detach().reshape({-1});
        TORCH_CHECK_VALUE(load_values.device().is_cpu() && load_values.scalar_type() == at::kDouble &&
                              load_values.numel() == static_cast<int64_t>(snapshot.load_parameter_count()) &&
                              at::isfinite(load_values).all().item<bool>(),
                          "Invalid assembly load parameters");
        int64_t parameter_offset = 0;
        for (auto &entry : snapshot.m_loads)
        {
            auto &load = entry.object();
            const auto parameter_count = load.parameters().numel();
            load.set_parameters(load_values.narrow(0, parameter_offset, parameter_count));
            parameter_offset += parameter_count;
        }
        apply_materials(snapshot);
        return share_tensor_assembly(snapshot);
    }

    void Assembly::allocate_layout()
    {
        std::vector<int64_t> offsets{0};
        std::vector<at::Tensor> coordinate_blocks;
        for (const std::string namespace_name : {"instance", "rp", "load", "constraint", "boundary"})
            for (const auto &[name, definition] : registry(namespace_name)->entries())
            {
                const auto block_shape = namespace_name == "instance"
                                       ? m_parts
                                             ->get(definition->read(&InstanceMembers::m_part_name).toStringRef())
                                             ->read(&PartMembers::m_nodes)
                                             .toTensor()
                                             .sizes()
                                             .vec()
                                       : index_values(definition->read(&ObjectMembers::m_rgc_requirements));
                auto coordinates = at::zeros(block_shape, at::TensorOptions().device(at::kCPU).dtype(at::kDouble));
                if (namespace_name == "rp")
                    coordinates[-1] = 1e-5;
                definition->write(&ObjectMembers::m_rgc_index, static_cast<int64_t>(coordinate_blocks.size()));
                definition->write(&ObjectMembers::m_index_start, offsets.back());
                offsets.push_back(offsets.back() + coordinates.numel());
                coordinate_blocks.push_back(std::move(coordinates));
            }
        m_offsets = std::move(offsets);
        m_coordinates = std::move(coordinate_blocks);
        m_reduction.reset();
        m_snapshot.reset();
    }
    at::Tensor Assembly::nodes() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, instance] : m_instances->entries())
        {
            const auto part = m_parts->get(instance->read(&InstanceMembers::m_part_name).toStringRef());
            fields.push_back(instance_coordinates(*instance, *part));
        }
        return fields.empty() ? at::empty({0, 3}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }
    std::vector<at::Tensor> Assembly::expand(const at::Tensor &p_generalized_coordinates) const
    {
        TORCH_CHECK_VALUE(m_reduction, "Initialize the assembly before expanding coordinates");
        const auto fields = m_reduction->redundant(p_generalized_coordinates, nodes());
        std::vector<int64_t> sizes;
        for (const auto &[name, instance] : m_instances->entries())
            sizes.push_back(m_parts
                                ->get(instance->read(&InstanceMembers::m_part_name).toStringRef())
                                ->read(&PartMembers::m_nodes)
                                .toTensor()
                                .size(0));
        auto result = fields.front().split_with_sizes(sizes);
        result.insert(result.end(), fields.begin() + 1, fields.end());
        for (const std::string namespace_name : {"load", "constraint", "boundary"})
        {
            const auto object_count = registry(namespace_name)->size();
            for (int64_t object_index = 0; object_index < object_count; ++object_index)
                result.push_back(fields.front().new_empty({0}));
        }
        return result;
    }
    at::Tensor Assembly::reduce(const std::vector<at::Tensor> &p_coordinate_blocks) const
    {
        TORCH_CHECK_VALUE(m_reduction, "Initialize the assembly before reducing coordinates");
        std::vector<at::Tensor> placed;
        for (const auto &[name, obj] : m_instances->entries())
            placed.push_back(p_coordinate_blocks.at(obj->read(&ObjectMembers::m_rgc_index).toInt()));
        std::vector<at::Tensor> fields{placed.empty() ? nodes() : at::cat(placed)};
        for (const auto &[name, obj] : m_reference_points->entries())
            fields.push_back(p_coordinate_blocks.at(obj->read(&ObjectMembers::m_rgc_index).toInt()));
        return m_reduction->reduced(fields);
    }
    at::Tensor Assembly::generalized_coordinates() const
    {
        TORCH_CHECK_VALUE(m_reduction, "Initialize the assembly before reading its coordinates");
        if (m_offsets.empty())
            return nodes().new_zeros({m_reduction->size()});
        return reduce(m_coordinates);
    }

    void Assembly::set_generalized_coordinates(const at::Tensor &p_generalized_coordinates)
    {
        const at::NoGradGuard no_grad;
        m_coordinates = expand(p_generalized_coordinates);
    }

    std::vector<at::Tensor> Assembly::retained_dofs() const
    {
        TORCH_CHECK_VALUE(m_reduction && !m_offsets.empty(), "Initialize the assembly before reading its coordinate mask");
        const auto mask = m_reduction->full_to_reduced().ge(0);
        TORCH_CHECK_VALUE(mask.numel() == m_offsets.back(), "Redundant coordinate layout changed");
        std::vector<at::Tensor> fields;
        fields.reserve(m_coordinates.size());
        for (size_t index = 0; index < m_coordinates.size(); ++index)
            fields.push_back(mask.narrow(0, m_offsets[index], m_offsets[index + 1] - m_offsets[index])
                                 .view(m_coordinates[index].sizes()));
        return fields;
    }
    Assembly::WorkCondition Assembly::work_conditions() const
    {
        const auto flags = [&](const std::string &p_namespace) {
            Flags result;
            for (const auto &[name, obj] : registry(p_namespace)->entries())
                result.insert(name, obj->read(&ObjectMembers::m_enabled).toOptional<bool>());
            return result;
        };
        LoadValues values;
        for (const auto &[name, obj] : m_loads->entries())
            values.insert(
                name, obj->read(&LoadMembers::m_parameter_storage).toTensor().detach().reshape({-1}).clone());
        return {flags("instance"), flags("load"), flags("constraint"), flags("boundary"), std::move(values)};
    }
    bool Assembly::set_work_conditions(const WorkCondition &p_conditions)
    {
        const auto &[instances, loads, constraints, boundaries, values] = p_conditions;
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, c10::IValue>> flags;
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, at::Tensor>> parameters;
        const auto collect = [&](const std::string &p_namespace, const Flags &p_selection) {
            const auto objects = registry(p_namespace);
            for (const auto &item : p_selection)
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
            parameters.emplace_back(m_loads->get(item.key()), item.value().reshape({-1}));
        for (auto &[object, flag] : flags)
            object->write(&ObjectMembers::m_enabled, std::move(flag));
        for (auto &[object, value] : parameters)
            object->write(&LoadMembers::m_parameter_storage, std::move(value));
        return !flags.empty();
    }
    at::Tensor Assembly::parameters() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, obj] : m_loads->entries())
            if (is_enabled(*obj))
                fields.push_back(obj->read(&LoadMembers::m_parameter_storage).toTensor().reshape({-1}));
        return fields.empty() ? at::empty({0}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }

    std::tuple<at::Tensor, at::Tensor> Assembly::variables() const
    {
        return {nodes(), parameters()};
    }
} // namespace torchfea
