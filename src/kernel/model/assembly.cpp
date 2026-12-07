#include "model/assembly.h"
#include "bindings/mesh_builder.h"
#include "bindings/coordinate_fields.h"
#include "bindings/definition_initialization.h"
#include "model/elements/reference_cell.h"
#include "utils/rotation.h"
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <cmath>
#include <set>
#include <span>
#include <unordered_map>

#include "model/loads/base.h"
#include <torch/csrc/autograd/autograd.h>
#include <limits>
#include <type_traits>
namespace torchfea
{
    void Assembly::apply_block_materials(Assembly &p_snapshot, const std::string &p_block_key,
                                         const DefinitionFields &p_element_block)
    {
        auto &regions = p_snapshot.m_material_overrides[p_block_key];
        regions.clear();
        const auto materials =
            p_element_block.get_field(&ElementMembers::m_materials).value();
        const auto assigned_regions =
            p_element_block.index_names(&MeshSetsMembers::m_material_element_indices);
        const bool covers_whole_block = assigned_regions.empty();
        const auto element_count = p_element_block.get_field(&ElementMembers::m_connectivity).value().size(0);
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

    void Assembly::apply_materials(Assembly &p_snapshot) const
    {
        for (const auto &[name, instance] : _instances->entries())
        {
            const auto part = _parts->get(instance->get_field(&InstanceMembers::m_part_name).value());
            for (const auto &[key, block] :
                 part->get_field(&PartMembers::m_elems).value()->entries())
                apply_block_materials(p_snapshot, p_snapshot.m_placed_mesh->table_name(name, key), *block);
        }
    }

    void Assembly::_copy_part_placements(Assembly &p_assembly) const
    {
        p_assembly.invalidate_part_geometry();
        for (const auto &[name, object] : _instances->entries())
        {
            const auto part_name = object->get_field(&InstanceMembers::m_part_name).value();
            if (!p_assembly.m_part_nodes.contains(part_name))
            {
                const auto nodes = _parts->get(part_name)->get_field(&PartMembers::m_nodes).value();
                p_assembly.m_part_nodes.emplace(part_name, nodes.detach().clone());
            }
            const auto translation = object->get_field(&InstanceMembers::m_translation);
            const auto rotation = object->get_field(&InstanceMembers::m_rotation);
            p_assembly.m_placed_instances.try_emplace(
                name, part_name,
                translation ? std::optional{translation->detach().clone()} : std::nullopt,
                rotation ? std::optional{rotation->detach().clone()} : std::nullopt);
        }
    }

    std::shared_ptr<const Part> Assembly::_initialize_part(const std::string &p_instance_name, int64_t p_first_node,
                                                          Tensor p_nodes, bool p_with_tangent) const
    {
        auto part = std::make_shared<Part>(std::move(p_nodes));
        const auto add_element = [&](ElementBlock p_block, std::optional<MaterialRegion> p_region = {}) {
            for (auto &node : p_block.m_indices)
                node -= static_cast<int32_t>(p_first_node);
            part->add_element(std::move(p_block), std::move(p_region));
        };
        const auto &mesh = *m_placed_mesh;
        const auto &materials = m_material_overrides;
        const bool single_part_mesh = mesh.m_instance_order.empty();
        if (single_part_mesh)
        {
            for (const auto &block : mesh.m_element_blocks)
                if (!materials.contains(block.m_type))
                    add_element(block);
        }

        const auto prefix = mesh.table_name(p_instance_name, "");
        for (auto entry = materials.lower_bound(prefix); entry != materials.end() && entry->first.starts_with(prefix);
             ++entry)
        {
            const auto &[block_name, regions] = *entry;
            const auto &type = mesh.block_type(block_name);
            const auto &cells = mesh.m_cells.at(block_name);
            const auto width = reference_cell(type).m_coefficients.size();
            for (const auto &region : regions)
            {
                ElementBlock block;
                block.m_type = type;
                if (region.m_whole_block)
                    block.m_indices = cells;
                else
                {
                    block.m_indices.reserve(region.m_rows.size() * width);
                    for (const int element_row : region.m_rows)
                    {
                        if (element_row < 0 || static_cast<size_t>(element_row) >= cells.size() / width)
                            throw std::invalid_argument("Material row out of range");
                        const auto first = cells.begin() + element_row * width;
                        block.m_indices.insert(block.m_indices.end(), first, first + width);
                    }
                }
                if (!block.m_indices.empty())
                    add_element(std::move(block), region);
            }
        }
        part->initialize(p_with_tangent);
        return part;
    }

    c10::intrusive_ptr<DefinitionRegistry> Assembly::registry(const std::string &p_kind) const
    {
        if (p_kind == "part")
            return _parts;
        if (p_kind == "instance")
            return _instances;
        if (p_kind == "load")
            return _loads;
        if (p_kind == "boundary")
            return _boundarys;
        if (p_kind == "constraint")
            return _constraints;
        if (p_kind == "rp")
            return _reference_points;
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
        const auto point = _reference_points->get(p_name);
        const auto rgc_index = point->get_object_field(ObjectMembers::_RGC_index).value();
        return static_cast<int>(rgc_index - _instances->size());
    }

    void Assembly::place_load(Assembly &p_snapshot, const std::string &p_name,
                              const DefinitionFields &p_definition) const
    {
        const auto kind = p_definition.load_kind();
        TORCH_CHECK_VALUE(kind, "Unsupported native load ", p_definition.m_type);
        const auto parameters = p_definition.load_parameters().reshape({-1}).contiguous();
        switch (*kind)
        {
        case LoadKind::pressure:
            p_snapshot.add_load(p_name,
                                Pressure(p_definition.get_field(&SelectionMembers::m_instance_name).value(),
                                         p_definition.get_field(&LoadMembers::m_surface_set).value(), parameters));
            break;
        case LoadKind::body_force:
            p_snapshot.add_load(p_name,
                                BodyForce(p_definition.get_field(&BodyForceMembers::m_instance_name).value(),
                                          p_definition.get_field(&BodyForceMembers::m_element_name).value(), parameters));
            break;
        case LoadKind::penalty_dof:
        {
            const auto name = p_definition.get_field(&PenaltyDoFMembers::m_object_name).value();
            const auto target = resolve(p_definition.get_field(&PenaltyDoFMembers::m_object_type).value(), name);
            TORCH_CHECK_VALUE(target == "instance" || target == "rp", "Penalty target has no coordinate block");
            const auto local_dof = p_definition.get_field(&PenaltyDoFMembers::m_local_dof).value();
            if (target == "rp")
                p_snapshot.add_load(p_name, Penalty_DoF(reference_index(name), local_dof, parameters));
            else
                p_snapshot.add_load(p_name, Penalty_DoF(name, local_dof, parameters));
            break;
        }
        case LoadKind::concentrated_force:
        case LoadKind::moment:
        case LoadKind::spring_rp_rp:
        case LoadKind::spring_rp_point:
        case LoadKind::single_dof_joint:
        case LoadKind::spherical_joint:
        {
            const auto reference = reference_index(p_definition.get_field(&SelectionMembers::m_rp_name).value());
            if (*kind == LoadKind::concentrated_force)
                p_snapshot.add_load(p_name, Concentrate_Force(reference, parameters));
            else if (*kind == LoadKind::moment)
                p_snapshot.add_load(p_name, Moment(reference, parameters));
            else if (*kind == LoadKind::spring_rp_point)
                p_snapshot.add_load(p_name, Spring_RP_Point(reference, parameters));
            else
            {
                const auto second = reference_index(p_definition.get_field(&SelectionMembers::m_second_rp_name).value());
                if (*kind == LoadKind::spring_rp_rp)
                    p_snapshot.add_load(p_name, Spring_RP_RP(reference, second, parameters));
                else if (*kind == LoadKind::single_dof_joint)
                    p_snapshot.add_load(p_name, SingleDoFJoint(reference, second, parameters));
                else
                    p_snapshot.add_load(p_name, SphericalJoint(reference, second, parameters));
            }
            break;
        }
        case LoadKind::contact:
            p_snapshot.add_load(p_name,
                                Contact(p_definition.get("instance_name1").toStringRef(),
                                        p_definition.get("instance_name2").toStringRef(),
                                        p_definition.get("surface_name1").toStringRef(),
                                        p_definition.get("surface_name2").toStringRef(), parameters,
                                        p_definition.get("mesh_size").toDouble(),
                                        p_definition.get("pair_batch_size").toInt()));
            break;
        case LoadKind::contact_self:
            p_snapshot.add_load(p_name,
                                ContactSelf(p_definition.get("instance_name").toStringRef(),
                                            p_definition.get("surface_name").toStringRef(),
                                            p_definition.get("_ignore_min_normal").toDouble(),
                                            p_definition.get("_ignore_max_normal").toDouble(),
                                            p_definition.get("_initial_detact_ratio").toDouble(), parameters,
                                            p_definition.get("mesh_size").toDouble(),
                                            p_definition.get("pair_batch_size").toInt()));
            break;
        }
    }

    bool Assembly::is_enabled(const DefinitionFields &p_object)
    {
        return p_object.get_object_field(ObjectMembers::enabled).value_or(true);
    }

    Tensor Assembly::instance_coordinates(const DefinitionFields &p_instance, const DefinitionFields &p_part)
    {
        const Instance instance(p_instance.get_field(&InstanceMembers::m_part_name).value(),
                                p_instance.get_field(&InstanceMembers::m_translation),
                                p_instance.get_field(&InstanceMembers::m_rotation));
        return instance.nodes(p_part.get_field(&PartMembers::m_nodes).value());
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

    void Assembly::initialize()
    {
        if (m_placed_mesh && _GC_list_indexStart.empty() &&
            _instances->size() == 0 && _reference_points->size() == 0)
            return;
        _Initializer::initialize(*this);
        _initialize_placed_model();
    }

    void Assembly::refresh_coordinates()
    {
        if (_GC_list_indexStart.empty())
            return initialize();
        _Initializer::_initialize_instance_with_part(*this);
        _Initializer::_initialize_enabled_objects(*this);
        _initialize_placed_model();
    }

    void Assembly::_Initializer::initialize(Assembly &assembly)
    {
        _sort_objects(assembly);
        _initialize_instance_with_part(assembly);
        _initialize_RGC(assembly);
        _initialize_objects(assembly);
        _initialize_enabled_objects(assembly);
    }

    void Assembly::_Initializer::_sort_objects(Assembly &assembly)
    {
        for (const std::string kind : {"part", "instance", "load", "constraint", "boundary", "rp"})
            assembly.registry(kind)->sort();
    }

    void Assembly::link_instance_parts()
    {
        _Initializer::_initialize_instance_with_part(*this);
    }

    void Assembly::_Initializer::_initialize_instance_with_part(Assembly &assembly)
    {
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>,
                              c10::intrusive_ptr<DefinitionFields>>> bindings;
        for (const auto &[instance_name, instance] : assembly._instances->entries())
        {
            const auto part_name = instance->get_field(&InstanceMembers::m_part_name).value();
            bindings.emplace_back(instance, assembly._parts->get(part_name));
        }
        for (const auto &[instance, part] : bindings)
            instance->write(&InstanceMembers::m_part, part);
    }

    void Assembly::_Initializer::_initialize_enabled_objects(Assembly &assembly)
    {
        std::vector<std::string> constraint_names;
        std::vector<Tensor> read_indices;
        std::vector<Tensor> write_indices;
        for (const auto &[constraint_name, constraint] : assembly._constraints->entries())
        {
            if (!is_enabled(*constraint))
                continue;
            initialize_condition(*constraint, assembly);
            constraint_names.push_back(constraint_name);
            read_indices.push_back(couple_dofs(*constraint, assembly._RGC_list_indexStart, true));
            write_indices.push_back(couple_dofs(*constraint, assembly._RGC_list_indexStart, false));
        }
        std::vector<std::string> boundary_names;
        for (const auto &[name, boundary] : assembly._boundarys->entries())
            if (is_enabled(*boundary))
            {
                initialize_condition(*boundary, assembly);
                boundary_names.push_back(name);
            }
        assembly._constraints_forward = _build_constraint_execution_plan(constraint_names, read_indices, write_indices);
        assembly._boundarys_enabled = std::move(boundary_names);
    }

    std::vector<std::string> Assembly::_build_constraint_execution_plan(const std::vector<std::string> &p_constraint_names,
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
        std::vector<std::string> forward;
        forward.reserve(constraint_count);
        while (!ready.empty())
        {
            const size_t constraint_index = ready.begin()->second;
            ready.erase(ready.begin());
            forward.push_back(p_constraint_names[constraint_index]);
            for (const size_t consumer_index : consumers[constraint_index])
                if (--dependency_counts[consumer_index] == 0)
                    ready.emplace(p_constraint_names[consumer_index], consumer_index);
        }
        TORCH_CHECK_VALUE(forward.size() == constraint_count, "Kinematic constraint dependency cycle detected");
        return forward;
    }

    void Assembly::_initialize_placed_model()
    {
        // Place the part meshes before remapping their local index tables.
        MeshBuilder mesh_builder;
        const auto instance_definitions = _instances->entries();
        for (const auto &[name, instance] : instance_definitions)
        {
            const auto part = _parts->get(instance->get_field(&InstanceMembers::m_part_name).value());
            const auto reference_nodes = instance_coordinates(*instance, *part).to(at::kDouble).contiguous();
            const std::span coordinates(reference_nodes.const_data_ptr<double>(),
                                        static_cast<size_t>(reference_nodes.numel()));
            mesh_builder.add_instance(name, coordinates);
        }
        std::map<std::string, std::map<std::string, std::vector<Tensor>>> part_surfaces;
        size_t instance_index = 0;
        for (const auto &[name, instance] : instance_definitions)
        {
            const auto part_name = instance->get_field(&InstanceMembers::m_part_name).value();
            const auto part = _parts->get(part_name);
            const auto blocks = part->get_field(&PartMembers::m_elems).value();
            for (const auto &key : blocks->names())
            {
                const auto block = blocks->get(key);
                add_mesh_table(mesh_builder, instance_index, key, block->m_type,
                           block->get_field(&ElementMembers::m_connectivity).value());
            }
            for (const auto &set_name : part->index_names(&MeshSetsMembers::m_set_nodes))
                add_mesh_table(mesh_builder, instance_index, set_name, "",
                               part->index_set(&MeshSetsMembers::m_set_nodes, set_name));
            auto [part_entry, added_part] = part_surfaces.try_emplace(part_name);
            if (added_part)
            {
                const auto boundary = part->get_field(&PartMembers::m_surfaces).value();
                for (const auto &key : boundary->face_names())
                    part_entry->second.emplace(key, part->named_surface(key));
            }
            for (const auto &[key, faces] : part_entry->second)
                for (const auto &face : faces)
                    add_mesh_table(mesh_builder, instance_index, key, surface_name(face.size(1)), face);
            ++instance_index;
        }

        // Register conditions against the placed mesh before defining independent coordinates.
        Assembly compiled_assembly;
        compiled_assembly.m_work_conditions = get_work_conditions();
        compiled_assembly.m_placed_mesh = std::make_shared<PlacedMesh>(std::move(mesh_builder).finish());
        _copy_part_placements(compiled_assembly);
        apply_materials(compiled_assembly);
        std::map<std::string, int> reference_indices;
        for (const auto &[name, definition] : _instances->entries())
            if (!is_enabled(*definition))
                compiled_assembly.m_disabled_instances.insert(name);
        for (const auto &[name, definition] : _reference_points->entries())
        {
            const auto node = definition->get_field(&ReferencePointMembers::m_node).value()
                                  .reshape({3})
                                  .to(at::kDouble)
                                  .contiguous();
            Point location;
            std::ranges::copy(std::span(node.const_data_ptr<double>(), 3), location.begin());
            reference_indices[name] = compiled_assembly.add_reference_point({location, name});
        }
        for (const auto &[name, definition] : _boundarys->entries())
            if (is_enabled(*definition))
                compiled_assembly.m_boundaries.emplace_back(name, definition->boundary());
        for (const auto &name : _constraints_forward)
        {
            const auto definition = _constraints->get(name);
            const auto reference_name = definition->get_field(&SelectionMembers::m_rp_name).value();
            compiled_assembly.add_constraint(
                {definition->get_field(&SelectionMembers::m_instance_name).value(),
                 definition->get_field(&SelectionMembers::m_set_nodes_name).value(),
                 reference_indices.at(reference_name), name});
        }
        for (const auto &[name, definition] : _loads->entries())
            if (is_enabled(*definition))
                place_load(compiled_assembly, name, *definition);
        auto reduction = std::make_shared<const ReducedCoordinates>(compiled_assembly);
        auto retained = reduction->full_to_reduced().ge(0);
        auto _RGC_remain_index_flatten_next = at::nonzero(retained).flatten();
        std::vector<Tensor> RGC_remain_index;
        std::vector<int64_t> GC_list_indexStart{0};
        RGC_remain_index.reserve(_RGC_size.size());
        for (size_t index = 0; index < _RGC_size.size(); ++index)
        {
            const auto start = _RGC_list_indexStart[index];
            const auto size = _RGC_list_indexStart[index + 1] - start;
            auto mask = retained.narrow(0, start, size).view(_RGC_size[index]);
            GC_list_indexStart.push_back(GC_list_indexStart.back() + mask.count_nonzero().item<int64_t>());
            RGC_remain_index.push_back(std::move(mask));
        }
        m_placed_mesh = std::move(compiled_assembly.m_placed_mesh);
        m_disabled_instances = std::move(compiled_assembly.m_disabled_instances);
        m_loads = std::move(compiled_assembly.m_loads);
        m_boundaries = std::move(compiled_assembly.m_boundaries);
        m_reference_points = std::move(compiled_assembly.m_reference_points);
        m_constraints = std::move(compiled_assembly.m_constraints);
        m_work_conditions = std::move(compiled_assembly.m_work_conditions);
        m_material_overrides = std::move(compiled_assembly.m_material_overrides);
        m_part_nodes = std::move(compiled_assembly.m_part_nodes);
        m_placed_instances = std::move(compiled_assembly.m_placed_instances);
        m_reduction = std::move(reduction);
        _RGC_remain_index_flatten = std::move(_RGC_remain_index_flatten_next);
        _RGC_remain_index = std::move(RGC_remain_index);
        _GC_list_indexStart = std::move(GC_list_indexStart);
        m_reference.reset();
        m_device_reference.reset();
        _instances_enabled.clear();
        _loads_enabled.clear();
    }

    Assembly Assembly::snapshot(const std::optional<at::Tensor> &p_load_parameters) const
    {
        TORCH_CHECK_VALUE(m_reduction, "Initialize the assembly before creating a solver snapshot");
        auto snapshot = analysis_copy();
        snapshot.m_work_conditions = get_work_conditions();
        const auto coordinates = nodes().detach().to(at::kDouble).contiguous();
        auto part = std::make_shared<PlacedMesh>(*snapshot.m_placed_mesh);
        TORCH_CHECK_VALUE(coordinates.size(0) == static_cast<int64_t>(part->m_nodes.size()),
                          "The assembly mesh changed. Initialize the assembly again.");
        const auto coordinate_rows = coordinates.accessor<double, 2>();
        for (int64_t node_index = 0; node_index < coordinates.size(0); ++node_index)
            for (int64_t axis_index = 0; axis_index < coordinates.size(1); ++axis_index)
                part->m_nodes[node_index][axis_index] = coordinate_rows[node_index][axis_index];
        snapshot.m_placed_mesh = std::move(part);
        _copy_part_placements(snapshot);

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
            load.set_parameters(load_values.narrow(0, parameter_offset, parameter_count).clone());
            parameter_offset += parameter_count;
        }
        apply_materials(snapshot);
        return snapshot;
    }

    void Assembly::_Initializer::_initialize_RGC(Assembly &assembly)
    {
        std::vector<int64_t> offsets{0};
        std::vector<at::Tensor> coordinate_blocks;
        std::vector<std::vector<int64_t>> RGC_size;
        for (const std::string namespace_name : {"instance", "rp", "load", "constraint", "boundary"})
            for (const auto &[name, definition] : assembly.registry(namespace_name)->entries())
            {
                const auto block_shape = namespace_name == "instance"
                                       ? assembly._parts
                                             ->get(definition->get_field(&InstanceMembers::m_part_name).value())
                                             ->get_field(&PartMembers::m_nodes).value()
                                             .sizes()
                                             .vec()
                                       : definition->get_object_field(ObjectMembers::_RGC_requirements).value();
                auto coordinates = at::zeros(block_shape, at::TensorOptions().device(at::kCPU).dtype(at::kDouble));
                if (namespace_name == "rp")
                    coordinates[-1] = 1e-5;
                if (namespace_name == "instance")
                    definition->set_object_field(ObjectMembers::_RGC_requirements, std::optional{block_shape});
                definition->set_RGC_index(static_cast<int64_t>(coordinate_blocks.size()));
                offsets.push_back(offsets.back() + coordinates.numel());
                coordinate_blocks.push_back(std::move(coordinates));
                RGC_size.push_back(block_shape);
            }
        assembly._RGC_list_indexStart = std::move(offsets);
        assembly._RGC = std::move(coordinate_blocks);
        assembly._RGC_size = std::move(RGC_size);
        assembly.m_reduction.reset();
    }

    void Assembly::_Initializer::_initialize_objects(Assembly &assembly)
    {
        for (const auto &[name, part] : assembly._parts->entries())
            prepare_part(*part);
        for (const std::string kind : {"instance", "rp", "load", "constraint", "boundary"})
            for (const auto &[name, definition] : assembly.registry(kind)->entries())
                definition->initialize_object(assembly);
    }
    at::Tensor Assembly::nodes() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, instance] : _instances->entries())
        {
            const auto part = _parts->get(instance->get_field(&InstanceMembers::m_part_name).value());
            fields.push_back(instance_coordinates(*instance, *part));
        }
        return fields.empty() ? at::empty({0, 3}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }
    std::vector<at::Tensor> Assembly::_GC2RGC(const at::Tensor &GC) const
    {
        TORCH_CHECK_VALUE(m_reduction && GC.dim() == 1 && GC.numel() == m_reduction->size(),
                          "Invalid generalized coordinate count");
        if (_GC_list_indexStart.empty())
            return _RGC_fields(m_reduction->redundant_vector(GC, m_reference));

        std::vector<Tensor> RGC;
        RGC.reserve(_RGC_size.size());
        for (size_t index = 0; index < _RGC_size.size(); ++index)
        {
            const auto first = _GC_list_indexStart[index];
            const auto last = _GC_list_indexStart[index + 1];
            auto field = GC.new_zeros(_RGC_size[index]);
            field.index_put_({_RGC_remain_index[index].to(GC.device())}, GC.slice(0, first, last));
            RGC.push_back(std::move(field));
        }
        for (const auto &name : _constraints_forward)
        {
            const auto [index, value] = condition_coordinate(_constraints->get(name), RGC);
            RGC.at(index) = value;
        }
        for (const auto &name : _boundarys_enabled)
        {
            const auto [index, value] = condition_coordinate(_boundarys->get(name), RGC);
            RGC.at(index) = value;
        }
        return RGC;
    }

    at::Tensor Assembly::_RGC2GC(const std::vector<at::Tensor> &RGC) const
    {
        TORCH_CHECK_VALUE(m_reduction && RGC.size() == _RGC_size.size(),
                          "Invalid redundant coordinate block count");
        if (RGC.empty())
            return at::empty({0}, at::kDouble);
        std::vector<Tensor> flattened;
        flattened.reserve(RGC.size());
        for (const auto &field : RGC)
            flattened.push_back(field.flatten());
        return at::cat(flattened).index_select(0, _RGC_remain_index_flatten.to(RGC.front().device()));
    }

    at::Tensor Assembly::generalized_coordinates() const
    {
        TORCH_CHECK_VALUE(m_reduction, "Initialize the assembly before reading its coordinates");
        if (_RGC.empty())
            return nodes().new_zeros({m_reduction->size()});
        return _RGC2GC(_RGC);
    }

    void Assembly::set_generalized_coordinates(const at::Tensor &p_generalized_coordinates)
    {
        const at::NoGradGuard no_grad;
        _RGC = _GC2RGC(p_generalized_coordinates);
    }

    std::vector<at::Tensor> Assembly::retained_dofs() const
    {
        TORCH_CHECK_VALUE(m_reduction, "Initialize the assembly before reading its coordinate mask");
        return _RGC_remain_index;
    }
    WorkCondition Assembly::get_work_conditions() const
    {
        const auto flags = [&](const std::string &p_namespace) {
            WorkCondition::Flags result;
            for (const auto &[name, obj] : registry(p_namespace)->entries())
                result.emplace(name, is_enabled(*obj));
            return result;
        };
        WorkCondition result;
        result.ins_enabled = flags("instance");
        result.load_enabled = flags("load");
        result.constraint_enabled = flags("constraint");
        result.boundary_enabled = flags("boundary");
        for (const auto &[name, obj] : _loads->entries())
            result.load_info.emplace_back(name, obj->load_parameters().detach().reshape({-1}).clone());
        return result;
    }
    bool Assembly::set_work_conditions(const WorkCondition &p_conditions)
    {
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, bool>> flags;
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, at::Tensor>> parameters;
        const auto collect = [&](const std::string &p_namespace, const WorkCondition::Flags &p_selection) {
            const auto objects = registry(p_namespace);
            for (const auto &[name, enabled] : p_selection)
            {
                auto obj = objects->get(name);
                if (is_enabled(*obj) != enabled)
                    flags.emplace_back(std::move(obj), enabled);
            }
        };
        collect("instance", p_conditions.ins_enabled);
        collect("load", p_conditions.load_enabled);
        collect("constraint", p_conditions.constraint_enabled);
        collect("boundary", p_conditions.boundary_enabled);
        for (const auto &[name, value] : p_conditions.load_info)
            parameters.emplace_back(_loads->get(name), value.reshape({-1}));
        for (auto &[object, flag] : flags)
            object->set_object_field(ObjectMembers::enabled, std::optional{flag});
        for (auto &[object, value] : parameters)
            object->write(&LoadMembers::m_parameter_storage, std::move(value));
        return !flags.empty();
    }
    at::Tensor Assembly::parameters() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, obj] : _loads->entries())
            if (is_enabled(*obj))
                fields.push_back(obj->get_field(&LoadMembers::m_parameter_storage).value().reshape({-1}));
        return fields.empty() ? at::empty({0}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }

    std::tuple<at::Tensor, at::Tensor> Assembly::variables() const
    {
        return {nodes(), parameters()};
    }
} // namespace torchfea

namespace torchfea
{
    namespace
    {
        /// Converts one point to a Cartesian Eigen vector.
        /// @param[in] p_point Three coordinates in model units.
        /// @return Cartesian vector.
        Eigen::Vector3d vector3(const Point &p_point)
        {
            return {p_point[0], p_point[1], p_point[2]};
        }
        using Mat = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
    } // namespace
    ReducedCoordinates::ReducedCoordinates(std::shared_ptr<const PlacedMesh> p_part,
                                           const std::vector<ReferencePoint> &p_references)
        : m_placed_mesh(std::move(p_part)), m_reference_points(p_references)
    {
        if (!m_placed_mesh)
            throw std::invalid_argument("The assembly has no placed mesh");
        const size_t references = m_reference_points.size();
        const auto node_dofs = 3 * m_placed_mesh->m_nodes.size();
        constexpr size_t reference_dofs = 6;
        if (node_dofs > INT32_MAX || (references && references > (INT32_MAX - node_dofs) / reference_dofs))
            throw std::length_error("Reduced coordinate count exceeds 32-bit indexing");
        m_dof.assign(node_dofs + reference_dofs * references, -1);
    }

    ReducedCoordinates::ReducedCoordinates(const Assembly &p_model)
        : ReducedCoordinates(p_model.m_placed_mesh, p_model.m_reference_points)
    {
        define_required_dofs(p_model);
    }

    void ReducedCoordinates::define_required_dofs(const Assembly &p_assembly)
    {
        const auto count = m_placed_mesh->m_nodes.size();
        const auto references = m_reference_points.size();
        m_fixed.assign(count, 0);
        std::vector<int> rp_fixed(references);
        for (const auto &[name, boundary] : p_assembly.m_boundaries)
            boundary->apply(p_assembly, m_fixed, rp_fixed);
        m_owner.assign(count, -1);
        for (const auto &constraint : p_assembly.m_constraints)
            constraint.assign_owners(p_assembly, references, m_owner);
        const auto activate = [&](size_t p_full) {
            m_dof[p_full] = static_cast<int>(m_rgc_remain.size());
            m_rgc_remain.push_back(p_full);
        };
        std::vector<bool> active(m_dof.size(), false);
        const auto activate_nodes = [&](const auto &p_indices) {
            for (int node : p_indices)
                std::fill_n(active.begin() + 3 * node, 3, true);
        };
        const auto &part = *m_placed_mesh;
        for (const auto &[name, indices] : part.m_cells)
            if (p_assembly.block_enabled(name))
                activate_nodes(indices);
        for (const auto &load : p_assembly.m_loads)
            load.object().mark_dofs(part, active);
        std::vector<std::vector<int64_t>> coupled(references);
        std::vector<int64_t> fixed_coupled_dofs;
        for (size_t node = 0; node < count; ++node)
        {
            if (m_owner[node] >= 0)
            {
                std::fill_n(active.begin() + 3 * count + 6 * m_owner[node], 6, true);
                coupled[m_owner[node]].push_back(node);
                for (int axis = 0; axis < 3; ++axis)
                    if (m_fixed[node] & (1 << axis))
                        fixed_coupled_dofs.push_back(3 * node + axis);
            }
            else
                for (int axis = 0; axis < 3; ++axis)
                    if (active[3 * node + axis] && !(m_fixed[node] & (1 << axis)))
                        activate(3 * node + axis);
        }
        for (size_t rp = 0; rp < references; ++rp)
        {
            for (int axis = 0; axis < 6; ++axis)
                if (active[3 * count + 6 * rp + axis] && !(rp_fixed[rp] & (1 << axis)))
                    activate(3 * count + 6 * rp + axis);
            m_coupled_nodes.push_back(at::tensor(coupled[rp], at::kLong));
            m_centers.push_back(at::tensor(at::ArrayRef<double>(m_reference_points[rp].node), at::kDouble));
        }
        m_rgc_remain_index = at::tensor(m_rgc_remain, at::kLong);
        m_fixed_coupled_dofs = at::tensor(fixed_coupled_dofs, at::kLong);
    }
    int ReducedCoordinates::size() const
    {
        return static_cast<int>(m_rgc_remain.size());
    }
    Kinematics ReducedCoordinates::evaluate(const Vector &p_gc, bool p_derivatives) const
    {
        if (p_gc.size() != size())
            throw std::invalid_argument("Invalid reduced coordinate count");
        Vector full = Vector::Zero(m_dof.size());
        for (int i = 0; i < size(); ++i)
            full[m_rgc_remain[i]] = p_gc[i];
        Kinematics kinematics;
        const auto &reference = m_placed_mesh->m_nodes;
        auto positions = reference;
        std::vector<Triplet> entries;
        entries.reserve(reference.size() * 3);
        std::vector<Mat> rotations;
        std::vector<std::array<Mat, 3>> first;
        for (size_t reference_index = 0; reference_index < m_reference_points.size();
             ++reference_index)
        {
            int start = 3 * reference.size() + 6 * reference_index + 3;
            auto rotation_vector = at::tensor({full[start], full[start + 1], full[start + 2]}, at::kDouble);
            if (!p_derivatives)
            {
                const auto matrix = rotation(rotation_vector).contiguous();
                rotations.emplace_back(Eigen::Map<const Mat>(matrix.const_data_ptr<double>()));
                continue;
            }
            const auto [matrix, jacobian, hessian] = rotation_derivatives(rotation_vector);
            const auto values = matrix.contiguous();
            rotations.emplace_back(Eigen::Map<const Mat>(values.const_data_ptr<double>()));
            first.emplace_back();
            kinematics.m_rotation_hessians.emplace_back();
            for (int axis = 0; axis < 3; ++axis)
            {
                const auto derivative = jacobian.select(2, axis).contiguous();
                first.back()[axis] = Eigen::Map<const Mat>(derivative.const_data_ptr<double>());
                for (int component = 0; component < 3; ++component)
                {
                    const auto derivative2 = hessian.select(2, axis).select(2, component).contiguous();
                    kinematics.m_rotation_hessians.back()[3 * axis + component] =
                        Eigen::Map<const Mat>(derivative2.const_data_ptr<double>());
                }
            }
        }
        for (size_t node_index = 0; node_index < positions.size(); ++node_index)
        {
            auto position = vector3(positions[node_index]);
            const int rp = m_owner[node_index];
            const size_t start = rp >= 0 ? 3 * reference.size() + 6 * rp : 3 * node_index;
            const auto offset =
                rp >= 0 ? (position - vector3(m_reference_points[rp].node)).eval()
                        : Eigen::Vector3d::Zero().eval();
            const Eigen::Vector3d displacement =
                rp >= 0 ? (full.segment<3>(start) + rotations[rp] * offset - offset).eval()
                        : full.segment<3>(start).eval();
            for (int axis = 0; axis < 3; ++axis)
            {
                if (m_fixed[node_index] & (1 << axis))
                    continue;
                positions[node_index][axis] += displacement[axis];
                full[3 * node_index + axis] = displacement[axis];
                if (!p_derivatives)
                    continue;
                if (m_dof[start + axis] >= 0)
                    entries.emplace_back(3 * node_index + axis, m_dof[start + axis], 1.);
                if (rp >= 0)
                    for (int rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
                    {
                        const auto column = m_dof[start + 3 + rotation_axis];
                        if (column >= 0)
                            entries.emplace_back(3 * node_index + axis, column,
                                                 first[rp][rotation_axis].row(axis).dot(offset));
                    }
            }
        }
        kinematics.m_position = points(positions);
        kinematics.m_rgc = at::tensor(at::ArrayRef<double>(full.data(), full.size()), at::kDouble);
        if (p_derivatives)
        {
            for (size_t reference_dof = 3 * positions.size(); reference_dof < m_dof.size(); ++reference_dof)
                if (m_dof[reference_dof] >= 0)
                    entries.emplace_back(reference_dof, m_dof[reference_dof], 1.);
            kinematics.m_jacobian.resize(m_dof.size(), size());
            kinematics.m_jacobian.setFromTriplets(entries.begin(), entries.end());
        }
        return kinematics;
    }
    Tensor ReducedCoordinates::expanded(const Tensor &p_gc) const
    {
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == size(), "Invalid reduced coordinate count");
        return at::zeros({static_cast<int64_t>(m_dof.size())}, p_gc.options())
            .index_copy(0, m_rgc_remain_index, p_gc);
    }

    Tensor ReducedCoordinates::redundant_vector(const Tensor &p_gc, const Tensor &p_reference) const
    {
        auto full = expanded(p_gc);
        const int64_t nodes = m_owner.size();
        auto displacement = full.narrow(0, 0, 3 * nodes).view({nodes, 3});
        for (size_t rp = 0; rp < m_coupled_nodes.size(); ++rp)
        {
            const auto motion = full.narrow(0, 3 * nodes + 6 * rp, 6);
            const auto &indices = m_coupled_nodes[rp];
            if (!indices.numel())
                continue;
            const auto offset = p_reference.index_select(0, indices) - m_centers[rp];
            const auto moved =
                motion.narrow(0, 0, 3) + offset.matmul(rotation(motion.narrow(0, 3, 3)).t()) - offset;
            displacement = displacement.index_copy(0, indices, moved);
        }
        if (m_fixed_coupled_dofs.numel())
            displacement = displacement.flatten().index_fill(0, m_fixed_coupled_dofs, 0).view({nodes, 3});
        return at::cat({displacement.flatten(), full.slice(0, 3 * nodes)});
    }

    std::vector<Tensor> ReducedCoordinates::redundant(const Tensor &p_gc, const Tensor &p_reference) const
    {
        const auto rgc = redundant_vector(p_gc, p_reference);
        const int64_t nodal_dofs = 3 * m_owner.size();
        std::vector<Tensor> fields{rgc.narrow(0, 0, nodal_dofs).view({-1, 3})};
        for (size_t reference = 0; reference < m_reference_points.size(); ++reference)
            fields.push_back(rgc.narrow(0, nodal_dofs + 6 * reference, 6));
        return fields;
    }

    Tensor ReducedCoordinates::displacement(const Tensor &p_gc, const Tensor &p_reference) const
    {
        return redundant_vector(p_gc, p_reference).narrow(0, 0, 3 * m_owner.size()).view({-1, 3});
    }

    Tensor ReducedCoordinates::reduced(at::TensorList p_fields) const
    {
        TORCH_CHECK_VALUE(p_fields.size() == 1 + m_reference_points.size(),
                          "Invalid RGC field count");
        std::vector<Tensor> flat;
        for (size_t i = 0; i < p_fields.size(); ++i)
        {
            TORCH_CHECK_VALUE(p_fields[i].numel() == (i == 0 ? 3 * m_owner.size() : 6),
                              "Invalid RGC field size");
            flat.push_back(p_fields[i].reshape({-1}));
        }
        return at::cat(flat).index_select(0, m_rgc_remain_index);
    }

    Sparse ReducedCoordinates::curvature(const Kinematics &p_kinematics, Eigen::Ref<const Vector> p_force) const
    {
        std::vector<Triplet> entries;
        for (size_t node_index = 0; node_index < m_owner.size(); ++node_index)
        {
            int reference_index = m_owner[node_index];
            if (reference_index < 0)
            {
                continue;
            }
            Eigen::Vector3d offset = vector3(m_placed_mesh->m_nodes[node_index]) -
                                     vector3(m_reference_points[reference_index].node);
            int start = 3 * m_owner.size() + 6 * reference_index + 3;
            Eigen::Vector3d force = p_force.segment<3>(3 * node_index);
            for (int axis = 0; axis < 3; ++axis)
                if (m_fixed[node_index] & (1 << axis))
                    force[axis] = 0;
            for (int rotation_axis = 0; rotation_axis < 3; ++rotation_axis)
            {
                for (int component = 0; component < 3; ++component)
                {
                    if (m_dof[start + rotation_axis] < 0 || m_dof[start + component] < 0)
                        continue;
                    entries.emplace_back(
                        m_dof[start + rotation_axis], m_dof[start + component],
                        force.dot(
                            p_kinematics.m_rotation_hessians[reference_index][3 * rotation_axis + component] *
                            offset));
                }
            }
        }
        Sparse result(size(), size());
        result.setFromTriplets(entries.begin(), entries.end());
        return result;
    }
} // namespace torchfea

namespace torchfea
{
    void Assembly::initialize_evaluation(bool p_with_tangent, const Tensor &p_reference,
                                         const Tensor &p_load_parameters)
    {
        const auto source_reference = p_reference;
        m_reference.reset();
        const bool placed_only = _GC_list_indexStart.empty();
        if (!m_reduction || placed_only)
            m_reduction = std::make_shared<const ReducedCoordinates>(*this);
        const auto &mesh = placed_mesh();
        const auto reference = source_reference.defined() ? source_reference : points(mesh.m_nodes);
        m_device_reference = reference.to(m_device);
        _instances_enabled.clear();
        _loads_enabled = m_loads;

        // Placed meshes from the INP and array interfaces have no editable RGC fields.
        const auto &instances = mesh.m_instance_order;
        const bool unqualified_instance = instances.empty() && !mesh.m_name.empty();
        if (placed_only)
        {
            _RGC_size.clear();
            _RGC_list_indexStart.assign(1, 0);
            const auto add_instance = [&](int64_t node_count) {
                _RGC_size.push_back({node_count, 3});
                _RGC_list_indexStart.push_back(_RGC_list_indexStart.back() + 3 * node_count);
            };
            if (unqualified_instance)
                add_instance(m_device_reference.size(0));
            else
                for (const auto &name : instances)
                    add_instance(static_cast<int64_t>(mesh.m_instance_sizes.at(name)));
            for (size_t rp_index = 0; rp_index < m_reference_points.size(); ++rp_index)
            {
                _RGC_size.push_back({6});
                _RGC_list_indexStart.push_back(_RGC_list_indexStart.back() + 6);
            }
            const auto retained = m_reduction->full_to_reduced().ge(0);
            _RGC_remain_index = _RGC_fields(retained);
            _RGC_remain_index_flatten = at::nonzero(retained).flatten();
        }

        // An explicit differentiable reference gives every placed node its own coordinates.
        const bool share_parts = !m_placed_instances.empty() &&
                                 (!source_reference.defined() ||
                                  (!source_reference.requires_grad() &&
                                   at::equal(source_reference, points(mesh.m_nodes))));
        std::map<std::string, std::shared_ptr<const Part>> parts;
        const auto initialize_instance = [&](const std::string &name, int64_t RGC_index) {
            const bool enabled = !m_disabled_instances.contains(name);
            m_work_conditions.ins_enabled.insert_or_assign(name, enabled);
            if (!enabled)
                return;
            const auto first_node = index_start(RGC_index) / 3;
            const auto node_count = _RGC_size.at(RGC_index).front();
            const auto instance_reference = m_device_reference.narrow(0, first_node, node_count);
            const auto placement = m_placed_instances.find(name);
            if (share_parts && placement != m_placed_instances.end())
            {
                auto instance = placement->second;
                auto [entry, added] = parts.try_emplace(instance.part_name);
                if (added)
                    entry->second = _initialize_part(
                        name, first_node, m_part_nodes.at(instance.part_name).to(instance_reference), p_with_tangent);
                instance.initialize(entry->second, RGC_index, first_node, instance_reference);
                _instances_enabled.push_back(std::move(instance));
            }
            else
            {
                auto part = _initialize_part(name, first_node, instance_reference, p_with_tangent);
                _instances_enabled.emplace_back(name).initialize(std::move(part), RGC_index, first_node, instance_reference);
            }
        };
        if (unqualified_instance)
            initialize_instance(mesh.m_name, 0);
        else
        {
            _instances_enabled.reserve(instances.size());
            for (size_t index = 0; index < instances.size(); ++index)
                initialize_instance(instances[index], static_cast<int64_t>(index));
        }

        for (const auto &[name, boundary] : m_boundaries)
            m_work_conditions.boundary_enabled.emplace(name, true);
        for (const auto &constraint : m_constraints)
            m_work_conditions.constraint_enabled.emplace(constraint.m_name, true);
        auto &named_loads = m_work_conditions.load_info;
        std::map<std::string, size_t> load_positions;
        for (size_t index = 0; index < named_loads.size(); ++index)
            load_positions.emplace(named_loads[index].first, index);
        const auto working_parameters =
            (p_load_parameters.defined() ? p_load_parameters : at::tensor(load_parameters(), at::kDouble))
                .to(m_device);
        int64_t parameter_offset = 0;
        for (auto &entry : _loads_enabled)
        {
            auto &load = entry.object();
            const auto parameter_count = load.parameters().numel();
            // Reference data uses the prescribed values even when evaluation uses a design tensor.
            load.initialize(*this);
            load.set_parameters(working_parameters.narrow(0, parameter_offset, parameter_count));
            m_work_conditions.load_enabled.emplace(entry.m_name, true);
            auto value = load.parameters().detach().cpu().clone();
            const auto [position, added] = load_positions.try_emplace(entry.m_name, named_loads.size());
            if (added)
                named_loads.emplace_back(entry.m_name, std::move(value));
            else
                named_loads[position->second].second = std::move(value);
            parameter_offset += parameter_count;
        }
        m_reference = reference;
    }

    int64_t Assembly::instance_RGC_index(const std::string &instance_name) const
    {
        const auto &mesh = placed_mesh();
        if (mesh.m_instance_order.empty() && mesh.m_name == instance_name && !instance_name.empty())
            return 0;
        const auto instance = std::ranges::find(mesh.m_instance_order, instance_name);
        if (instance == mesh.m_instance_order.end())
            throw std::out_of_range("Unknown instance " + instance_name);
        return std::distance(mesh.m_instance_order.begin(), instance);
    }

    int64_t Assembly::reference_point_RGC_index(int64_t rp_index) const
    {
        const auto &mesh = placed_mesh();
        const auto instance_count = mesh.m_instance_order.empty()
                                        ? static_cast<size_t>(!mesh.m_name.empty())
                                        : mesh.m_instance_order.size();
        return static_cast<int64_t>(instance_count) + rp_index;
    }

    std::vector<Tensor> Assembly::_RGC_fields(const Tensor &RGC_flat) const
    {
        std::vector<Tensor> RGC;
        RGC.reserve(_RGC_size.size());
        for (size_t index = 0; index < _RGC_size.size(); ++index)
        {
            const auto start = _RGC_list_indexStart[index];
            const auto count = _RGC_list_indexStart[index + 1] - start;
            RGC.push_back(RGC_flat.narrow(0, start, count).view(_RGC_size[index]));
        }
        return RGC;
    }

    Tensor Assembly::_total_Potential_Energy(at::TensorList RGC) const
    {
        auto energy = m_device_reference.new_zeros({});
        for (const auto &ins : _instances_enabled)
            energy = energy + ins.potential_energy(RGC);
        for (const auto &entry : _loads_enabled)
        {
            const auto work = entry.object().get_potential_energy(RGC);
            if (work.defined())
                energy = energy - work;
        }
        return energy;
    }

    Tensor Assembly::potential_energy(const Tensor &GC) const
    {
        TORCH_CHECK_VALUE(m_reference.defined(), "Initialize assembly evaluation before computing energy");
        const auto RGC_flat = m_reduction->redundant_vector(GC, m_reference).to(m_device);
        return (_total_Potential_Energy(_RGC_fields(RGC_flat)) + RGC_flat.narrow(0, 0, 0).sum())
            .to(GC.device());
    }

    Tensor Assembly::assemble_force(const Tensor &GC) const
    {
        TORCH_CHECK_VALUE(m_reference.defined(), "Initialize assembly evaluation before assembling forces");
        const auto rgc = m_reduction->redundant_vector(GC, m_reference);
        const auto RGC_flat = rgc.to(m_device);
        const auto RGC = _RGC_fields(RGC_flat);
        auto R0 = at::zeros_like(RGC_flat);
        for (const auto &ins : _instances_enabled)
        {
            const auto entries = ins.structural_stiffness(RGC, true);
            if (!entries.empty())
                R0 = R0.index_add(0, entries[0], entries[1]);
        }
        for (const auto &entry : _loads_enabled)
        {
            const auto entries = entry.object().get_stiffness(RGC, true);
            if (!entries.empty())
                R0 = R0.index_add(0, entries[0], -entries[1]);
        }

        // Applies the transpose of the coordinate map while retaining reference geometry derivatives.
        return torch::autograd::grad({rgc}, {GC}, {R0.to(GC.device())}, true, true).front();
    }

    void Assembly::set_load_factor(double factor)
    {
        for (auto &entry : _loads_enabled)
            std::visit([factor](auto &load) {
                if constexpr (std::is_base_of_v<ContinuousLoad, std::decay_t<decltype(load)>>)
                    load.continuation_factor(factor);
            }, entry.m_model);
    }

    int Assembly::size() const
    {
        TORCH_CHECK_VALUE(m_reduction, "Initialize the assembly before reading its coordinates");
        return m_reduction->size();
    }
    Evaluation Assembly::evaluate(const Vector &p_generalized_coordinates, bool p_derivatives)
    {
        TORCH_CHECK_VALUE(m_reference.defined(), "Initialize assembly evaluation before assembling the response");
        at::AutoGradMode enable_grad(p_derivatives);
        const auto kinematics = m_reduction->evaluate(p_generalized_coordinates, p_derivatives);
        const auto RGC_flat = kinematics.m_rgc.to(m_device);
        const auto RGC = _RGC_fields(RGC_flat);
        Evaluation evaluation;
        evaluation.m_energy = _total_Potential_Energy(RGC).item<double>();
        if (!p_derivatives)
            return evaluation;

        auto force = at::zeros_like(RGC_flat);
        std::vector<Triplet> tangent_entries;
        for (const auto &ins : _instances_enabled)
        {
            const auto entries = ins.structural_stiffness(RGC);
            if (entries.empty())
                continue;
            force.index_add_(0, entries[0], entries[1]);
            append_tangent(entries[2], entries[3], 1., tangent_entries);
        }
        for (const auto &entry : _loads_enabled)
        {
            const auto entries = entry.object().get_stiffness(RGC);
            if (entries.empty())
                continue;
            force.index_add_(0, entries[0], -entries[1]);
            append_tangent(entries[2], entries[3], -1., tangent_entries);
        }

        const auto host_force = force.cpu().contiguous();
        const Eigen::Map<const Vector> residual(host_force.const_data_ptr<double>(), host_force.numel());
        const auto dof_count = m_reduction->redundant_size();
        Sparse tangent(dof_count, dof_count);
        tangent.setFromTriplets(tangent_entries.begin(), tangent_entries.end());
        const Sparse transpose = kinematics.m_jacobian.transpose();
        evaluation.m_residual = transpose * residual;
        evaluation.m_tangent = transpose * (tangent * kinematics.m_jacobian) +
                               m_reduction->curvature(kinematics, residual);
        return evaluation;
    }

    void Assembly::append_tangent(const Tensor &K_indices, const Tensor &K_values, double p_weight,
                                          std::vector<Triplet> &p_entries) const
    {
        const auto host_indices = K_indices.cpu();
        const auto host_rows = host_indices.select(0, 0);
        const auto host_columns = host_indices.select(0, 1);
        const auto host_values = K_values.cpu();
        const auto rows = host_rows.accessor<int64_t, 1>();
        const auto columns = host_columns.accessor<int64_t, 1>();
        const auto values = host_values.accessor<double, 1>();
        const auto dof_count = static_cast<int64_t>(m_reduction->redundant_size());
        TORCH_CHECK_VALUE(rows.size(0) == values.size(0) && columns.size(0) == values.size(0),
                          "COO tangent indices and values have different lengths");
        const auto capacity = static_cast<size_t>(std::numeric_limits<int>::max());
        if (static_cast<size_t>(values.size(0)) > capacity - p_entries.size())
            throw std::length_error("Assembly tangent exceeds 32-bit sparse capacity");
        for (int64_t entry = 0; entry < values.size(0); ++entry)
        {
            const auto row = rows[entry];
            const auto column = columns[entry];
            TORCH_CHECK_INDEX(row >= 0 && row < dof_count && column >= 0 && column < dof_count,
                              "COO tangent indices are outside the redundant coordinates");
            p_entries.emplace_back(static_cast<int>(row), static_cast<int>(column), p_weight * values[entry]);
        }
    }
    Tensor Assembly::displacement(const Vector &p_generalized_coordinates) const
    {
        TORCH_CHECK_VALUE(m_reference.defined(), "Initialize assembly evaluation before computing displacement");
        return m_reduction->evaluate(p_generalized_coordinates, false).m_position - m_reference;
    }

    bool Assembly::block_enabled(const std::string &p_block) const
    {
        const auto &owners = m_placed_mesh->m_block_instances;
        return m_disabled_instances.empty() ||
               !m_disabled_instances.contains(owners.empty() ? m_placed_mesh->m_name : owners.at(p_block));
    }

    Tensor Assembly::assemble_force(const Tensor &p_gc, const Tensor &p_reference,
                                    const Tensor &p_loads) const
    {
        auto assembly = analysis_copy();
        assembly.initialize_evaluation(false, p_reference, p_loads);
        return assembly.assemble_force(p_gc);
    }

    Tensor Assembly::potential_energy(const Tensor &p_gc, const Tensor &p_reference,
                                              const Tensor &p_loads) const
    {
        auto assembly = analysis_copy();
        assembly.initialize_evaluation(false, p_reference, p_loads);
        return assembly.potential_energy(p_gc);
    }

    std::optional<std::reference_wrapper<const std::vector<int>>>
    Assembly::node_set(const std::string &p_key) const
    {
        const auto change = m_node_set_changes.find(p_key);
        if (change != m_node_set_changes.end())
            return change->second ? std::optional{std::cref(*change->second)} : std::nullopt;
        const auto found = m_placed_mesh->m_node_sets.find(p_key);
        return found == m_placed_mesh->m_node_sets.end() ? std::nullopt : std::optional{std::cref(found->second)};
    }

    const std::vector<int> &Assembly::require_node_set(const std::string &p_instance,
                                                              const std::string &p_node_set) const
    {
        if (!m_placed_mesh)
            throw std::invalid_argument("The assembly has no placed mesh");
        const auto nodes = node_set(m_placed_mesh->table_name(p_instance, p_node_set));
        if (!nodes)
            throw std::invalid_argument("Unknown instance or node set: " + p_instance + "/" + p_node_set);
        return nodes->get();
    }

    Assembly Assembly::analysis_copy() const
    {
        Assembly result;
        result.m_device = m_device;
        result.m_placed_mesh = m_placed_mesh;
        result.m_node_set_changes = m_node_set_changes;
        result.m_disabled_instances = m_disabled_instances;
        result.m_material_overrides = m_material_overrides;
        result.m_loads = m_loads;
        result.m_boundaries = m_boundaries;
        result.m_reference_points = m_reference_points;
        result.m_constraints = m_constraints;
        result.m_work_conditions = m_work_conditions;
        result.m_part_nodes = m_part_nodes;
        result.m_placed_instances = m_placed_instances;
        for (auto &entry : result.m_loads)
        {
            auto &load = entry.object();
            load.set_parameters(load.parameters().clone());
        }
        return result;
    }

    void Assembly::invalidate_part_material(const std::string &p_block)
    {
        const auto instance = m_placed_mesh->m_block_instances.find(p_block);
        if (instance != m_placed_mesh->m_block_instances.end())
            m_placed_instances.erase(instance->second);
    }

    void Assembly::invalidate_part_geometry()
    {
        m_placed_instances.clear();
        m_part_nodes.clear();
    }
    size_t Assembly::load_parameter_count() const
    {
        size_t count = 0;
        for (const auto &load : m_loads)
            count += load.object().values().size();
        return count;
    }
    std::vector<double> Assembly::load_parameters() const
    {
        std::vector<double> values;
        for (const auto &load : m_loads)
        {
            const auto prescribed = load.object().values();
            values.insert(values.end(), prescribed.begin(), prescribed.end());
        }
        return values;
    }
    void Assembly::add_load(std::string p_name, RegisteredLoad::Model p_load)
    {
        RegisteredLoad entry{std::move(p_name), std::move(p_load)};
        const auto &load = entry.object();
        const auto values = load.values();
        if (!m_placed_mesh || values.size() != torchfea::load_parameter_count(load.kind()) ||
            !std::all_of(values.begin(), values.end(),
                         [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Invalid load parameters");
        load.validate_target(*m_placed_mesh, m_reference_points.size());
        if (entry.m_name.empty() || std::any_of(m_loads.begin(), m_loads.end(), [&](const RegisteredLoad &p_other) {
                return p_other.m_name == entry.m_name;
            }))
            throw std::invalid_argument("Empty or duplicate load name");
        m_loads.push_back(std::move(entry));
    }
    int Assembly::add_reference_point(ReferencePoint p_reference)
    {
        if (m_reference_points.size() >= INT32_MAX ||
            !std::all_of(p_reference.node.begin(), p_reference.node.end(),
                         [](double p_coordinate) { return std::isfinite(p_coordinate); }))
        {
            throw std::invalid_argument("Invalid reference point");
        }
        m_reference_points.push_back(p_reference);
        return static_cast<int>(m_reference_points.size() - 1);
    }
    void Assembly::add_constraint(Couple p_constraint)
    {
        require_node_set(p_constraint.instance_name, p_constraint.set_nodes_name);
        if (p_constraint.m_reference_point < 0 ||
            static_cast<size_t>(p_constraint.m_reference_point) >= m_reference_points.size())
        {
            throw std::invalid_argument("Unknown reference point for coupling");
        }
        m_constraints.push_back(std::move(p_constraint));
    }
} // namespace torchfea
