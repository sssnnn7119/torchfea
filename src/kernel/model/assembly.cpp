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
#include <string_view>
#include <unordered_map>

#include "model/loads/body_force.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/contact.h"
#include "model/loads/joint.h"
#include "model/loads/moment.h"
#include "model/loads/penalty_dof.h"
#include "model/loads/pressure.h"
#include "model/loads/spring.h"
#include <torch/csrc/autograd/autograd.h>
#include <limits>
#include <type_traits>
namespace torchfea
{
    std::string Assembly::resolve(const std::string &p_kind, const std::string &p_name) const
    {
        const std::pair<std::string_view, const DefinitionRegistry *> namespaces[] = {
            {"boundary", _boundarys.get()}, {"constraint", _constraints.get()}, {"instance", _instances.get()},
            {"load", _loads.get()}, {"rp", _reference_points.get()}, {"part", _parts.get()},
        };
        std::string matching_namespace;
        for (const auto &[name, objects] : namespaces)
        {
            if (p_kind == name)
            {
                TORCH_CHECK_VALUE(objects->contains(p_name), "Unknown ", p_kind, " object: ", p_name);
                return p_kind;
            }
            if (p_kind == "auto" && name != "part" && objects->contains(p_name))
            {
                TORCH_CHECK_VALUE(matching_namespace.empty(), "Ambiguous object name: ", p_name);
                matching_namespace = name;
            }
        }
        TORCH_CHECK_VALUE(p_kind == "auto", "Unknown assembly namespace: ", p_kind);
        TORCH_CHECK_VALUE(!matching_namespace.empty(), "Unknown assembly object: ", p_name);
        return matching_namespace;
    }

    void Assembly::initialize()
    {
        for (const auto &objects : {_parts, _instances, _loads, _constraints, _boundarys, _reference_points})
            objects->sort();
        link_instance_parts();

        const DefinitionRegistry *object_registries[] = {
            _instances.get(), _reference_points.get(), _loads.get(), _constraints.get(), _boundarys.get(),
        };
        std::vector<int64_t> offsets{0};
        std::vector<Tensor> coordinate_blocks;
        std::vector<std::vector<int64_t>> RGC_size;
        for (const auto *objects : object_registries)
            for (const auto &[name, definition] : objects->entries())
            {
                std::vector<int64_t> block_shape;
                if (objects == _instances.get())
                {
                    const auto part = definition->get_field(&InstanceMembers::m_part).value();
                    block_shape = part->get_field(&PartMembers::m_nodes).value().sizes().vec();
                    definition->set_object_field(ObjectMembers::_RGC_requirements, std::optional{block_shape});
                }
                else
                    block_shape = definition->get_object_field(ObjectMembers::_RGC_requirements).value();

                auto coordinates = at::zeros(block_shape, at::TensorOptions().device(at::kCPU).dtype(at::kDouble));
                if (objects == _reference_points.get())
                    coordinates[-1] = 1e-5;
                definition->set_RGC_index(static_cast<int64_t>(coordinate_blocks.size()));
                offsets.push_back(offsets.back() + coordinates.numel());
                coordinate_blocks.push_back(std::move(coordinates));
                RGC_size.push_back(std::move(block_shape));
            }
        _RGC_list_indexStart = std::move(offsets);
        _RGC = std::move(coordinate_blocks);
        _RGC_size = std::move(RGC_size);
        _RGC_to_GC.reset();

        for (const auto &[name, part] : _parts->entries())
            prepare_part(*part);
        for (const auto *objects : object_registries)
            for (const auto &[name, definition] : objects->entries())
                definition->initialize_object(*this);

        _initialize_enabled_objects();
        _initialize_placed_model();
        define_required_DoFs();
        _initialize_evaluation(true);
    }

    void Assembly::refresh_coordinates()
    {
        if (_GC_list_indexStart.empty())
            return initialize();
        link_instance_parts();
        _initialize_enabled_objects();
        _initialize_placed_model();
        define_required_DoFs();
        _initialize_evaluation(true);
    }

    void Assembly::link_instance_parts()
    {
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>,
                              c10::intrusive_ptr<DefinitionFields>>> bindings;
        for (const auto &[instance_name, instance] : _instances->entries())
        {
            const auto part_name = instance->get_field(&InstanceMembers::m_part_name).value();
            bindings.emplace_back(instance, _parts->get(part_name));
        }
        for (const auto &[instance, part] : bindings)
            instance->write(&InstanceMembers::m_part, part);
    }

    void Assembly::initialize_placed_mesh(bool p_with_tangent)
    {

        define_required_DoFs();
        _initialize_evaluation(p_with_tangent);
    }

    Assembly Assembly::snapshot(const std::optional<at::Tensor> &p_load_parameters) const
    {
        TORCH_CHECK_VALUE(_RGC_to_GC.defined(), "Initialize the assembly before creating a solver snapshot");
        auto snapshot = analysis_copy();
        snapshot.m_work_conditions = get_work_conditions();
        snapshot.set_placed_nodes(nodes().to(at::kDouble).contiguous());
        _copy_part_placements(snapshot);
        for (auto &reference : snapshot.m_reference_points)
        {
            const auto node = _reference_points->get(reference.m_name)->get_field(&ReferencePointMembers::m_node).value();
            reference.node = node.to(at::kCPU, at::kDouble).reshape({3}).clone();
        }
        snapshot.set_load_parameters(p_load_parameters ? *p_load_parameters : parameters());
        apply_materials(snapshot);
        return snapshot;
    }

    Assembly Assembly::analysis_copy() const
    {
        Assembly result;
        result.m_device = m_device;
        result.m_placed_mesh = m_placed_mesh;
        result.m_placed_nodes = m_placed_nodes;
        result.m_node_set_changes = m_node_set_changes;
        result.m_disabled_instances = m_disabled_instances;
        result.m_material_overrides = m_material_overrides;
        result.m_boundaries = m_boundaries;
        result.m_reference_points = m_reference_points;
        result.m_constraints = m_constraints;
        result.m_work_conditions = m_work_conditions;
        result.m_part_nodes = m_part_nodes;
        result.m_placed_instances = m_placed_instances;
        result.m_loads.reserve(m_loads.size());
        for (const auto &[name, load] : m_loads)
        {
            auto copy = load->clone();
            copy->set_parameters(load->parameters().clone());
            result.m_loads.emplace_back(name, std::move(copy));
        }
        return result;
    }

    std::tuple<at::Tensor, at::Tensor> Assembly::variables() const
    {
        return {nodes(), parameters()};
    }

    at::Tensor Assembly::generalized_coordinates() const
    {
        TORCH_CHECK_VALUE(_RGC_to_GC.defined(), "Initialize the assembly before reading its coordinates");
        if (_RGC.empty())
            return nodes().new_zeros({size()});
        return _RGC2GC(_RGC);
    }

    void Assembly::set_generalized_coordinates(const at::Tensor &p_generalized_coordinates)
    {
        const at::NoGradGuard no_grad;
        _RGC = _GC2RGC(p_generalized_coordinates);
    }

    std::vector<at::Tensor> Assembly::_GC2RGC(const at::Tensor &GC) const
    {
        TORCH_CHECK_VALUE(_RGC_to_GC.defined() && GC.dim() == 1 && GC.numel() == size(),
                          "Invalid generalized coordinate count");
        const auto retained = _RGC_remain_index_flatten.to(GC.device());
        auto coordinates = GC.new_zeros({_RGC_list_indexStart.back()}).index_copy(0, retained, GC);
        auto RGC = _RGC_fields(coordinates);
        for (const auto &constraint : m_constraints)
            RGC = constraint.modify_RGC(std::move(RGC));
        if (_fixed_coupled_dofs.numel())
        {
            std::vector<Tensor> flattened;
            for (const auto &field : RGC)
                flattened.push_back(field.flatten());
            RGC = _RGC_fields(at::cat(flattened).index_fill(0, _fixed_coupled_dofs.to(GC.device()), 0));
        }
        return RGC;
    }

    at::Tensor Assembly::_RGC2GC(const std::vector<at::Tensor> &RGC) const
    {
        TORCH_CHECK_VALUE(_RGC_to_GC.defined() && RGC.size() == _RGC_size.size(),
                          "Invalid redundant coordinate block count");
        if (RGC.empty())
            return at::empty({0}, at::kDouble);
        std::vector<Tensor> flattened;
        flattened.reserve(RGC.size());
        for (const auto &field : RGC)
            flattened.push_back(field.flatten());
        return at::cat(flattened).index_select(0, _RGC_remain_index_flatten.to(RGC.front().device()));
    }

    std::vector<at::Tensor> Assembly::retained_dofs() const
    {
        TORCH_CHECK_VALUE(_RGC_to_GC.defined(), "Initialize the assembly before reading its coordinate mask");
        return _RGC_remain_index;
    }

    int Assembly::size() const
    {
        TORCH_CHECK_VALUE(_RGC_to_GC.defined(), "Initialize the assembly before reading its coordinates");
        return static_cast<int>(_RGC_remain_index_flatten.numel());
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

    Tensor Assembly::placed_nodes() const
    {
        TORCH_CHECK_VALUE(m_placed_mesh, "The assembly has no placed mesh");
        return m_placed_nodes.defined() ? m_placed_nodes : points(m_placed_mesh->m_nodes);
    }

    void Assembly::set_placed_nodes(Tensor p_nodes)
    {
        TORCH_CHECK_VALUE(m_placed_mesh && p_nodes.device().is_cpu() && p_nodes.scalar_type() == at::kDouble &&
                              p_nodes.sizes() == at::IntArrayRef({static_cast<int64_t>(m_placed_mesh->m_nodes.size()), 3}),
                          "Expected CPU float64 coordinates matching the placed mesh");
        p_nodes = p_nodes.contiguous();
        auto mesh = std::make_shared<PlacedMesh>(*m_placed_mesh);
        const auto rows = p_nodes.accessor<double, 2>();
        for (size_t node = 0; node < mesh->m_nodes.size(); ++node)
            for (int axis = 0; axis < 3; ++axis)
                mesh->m_nodes[node][axis] = rows[node][axis];
        m_placed_mesh = std::move(mesh);
        m_placed_nodes = std::move(p_nodes);
        _RGC_to_GC.reset();
        m_device_reference.reset();
        invalidate_part_geometry();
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

    bool Assembly::block_enabled(const std::string &p_block) const
    {
        const auto &owners = m_placed_mesh->m_block_instances;
        return m_disabled_instances.empty() ||
               !m_disabled_instances.contains(owners.empty() ? m_placed_mesh->m_name : owners.at(p_block));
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

    int Assembly::add_reference_point(ReferencePoint p_reference)
    {
        if (m_reference_points.size() >= INT32_MAX ||
            !p_reference.node.isfinite().all().item<bool>())
        {
            throw std::invalid_argument("Invalid reference point");
        }
        m_reference_points.push_back(std::move(p_reference));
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

    void Assembly::add_load(std::string p_name, std::shared_ptr<const BaseLoad> p_load)
    {
        if (!m_placed_mesh || !p_load)
            throw std::invalid_argument("Invalid load");
        const auto values = p_load->values();
        if (values.size() != torchfea::load_parameter_count(p_load->kind()) ||
            !std::all_of(values.begin(), values.end(),
                         [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Invalid load parameters");
        p_load->validate_target(*m_placed_mesh, m_reference_points.size());
        if (p_name.empty() || std::ranges::any_of(m_loads, [&](const auto &p_entry) {
                return p_entry.first == p_name;
            }))
            throw std::invalid_argument("Empty or duplicate load name");
        m_loads.emplace_back(std::move(p_name), std::move(p_load));
    }

    WorkCondition Assembly::get_work_conditions() const
    {
        const auto flags = [](const DefinitionRegistry &p_objects) {
            WorkCondition::Flags result;
            for (const auto &[name, obj] : p_objects.entries())
                result.emplace(name, is_enabled(*obj));
            return result;
        };
        WorkCondition result;
        result.ins_enabled = flags(*_instances);
        result.load_enabled = flags(*_loads);
        result.constraint_enabled = flags(*_constraints);
        result.boundary_enabled = flags(*_boundarys);
        for (const auto &[name, obj] : _loads->entries())
            result.load_info.emplace_back(name, obj->load_parameters().detach().reshape({-1}).clone());
        return result;
    }

    bool Assembly::set_work_conditions(const WorkCondition &p_conditions)
    {
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, bool>> flags;
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>, at::Tensor>> parameters;
        const auto collect = [&](const DefinitionRegistry &p_objects, const WorkCondition::Flags &p_selection) {
            for (const auto &[name, enabled] : p_selection)
            {
                auto obj = p_objects.get(name);
                if (is_enabled(*obj) != enabled)
                    flags.emplace_back(std::move(obj), enabled);
            }
        };
        collect(*_instances, p_conditions.ins_enabled);
        collect(*_loads, p_conditions.load_enabled);
        collect(*_constraints, p_conditions.constraint_enabled);
        collect(*_boundarys, p_conditions.boundary_enabled);
        for (const auto &[name, value] : p_conditions.load_info)
            parameters.emplace_back(_loads->get(name), value.reshape({-1}));
        for (auto &[object, flag] : flags)
            object->set_object_field(ObjectMembers::enabled, std::optional{flag});
        for (auto &[object, value] : parameters)
            object->write(&LoadMembers::m_parameter_storage, std::move(value));
        return !flags.empty();
    }

    void Assembly::set_load_factor(double factor)
    {
        for (const auto &load : _loads_enabled)
            if (const auto continuous = std::dynamic_pointer_cast<ContinuousLoad>(load))
                continuous->continuation_factor(factor);
    }

    size_t Assembly::load_parameter_count() const
    {
        size_t count = 0;
        for (const auto &[name, load] : m_loads)
            count += load->parameters().numel();
        return count;
    }

    std::vector<double> Assembly::load_parameters() const
    {
        std::vector<double> values;
        for (const auto &[name, load] : m_loads)
        {
            const auto prescribed = load->values();
            values.insert(values.end(), prescribed.begin(), prescribed.end());
        }
        return values;
    }

    void Assembly::set_load_parameters(const Tensor &p_parameters)
    {
        const auto values = p_parameters.reshape({-1});
        TORCH_CHECK_VALUE(values.device().is_cpu() && values.scalar_type() == at::kDouble &&
                              values.numel() == static_cast<int64_t>(load_parameter_count()) &&
                              at::isfinite(values).all().item<bool>(),
                          "Invalid assembly load parameters");
        auto updated = m_loads;
        int64_t offset = 0;
        for (auto &[name, load] : updated)
        {
            const auto count = load->parameters().numel();
            auto copy = load->clone();
            copy->set_parameters(values.narrow(0, offset, count).clone());
            load = std::move(copy);
            offset += count;
        }
        m_loads = std::move(updated);
        m_device_reference.reset();
    }

    void Assembly::set_load_parameters(size_t p_index, Tensor p_parameters)
    {
        auto &load = m_loads.at(p_index).second;
        auto copy = load->clone();
        copy->set_parameters(std::move(p_parameters));
        load = std::move(copy);
        m_device_reference.reset();
    }

    Tensor Assembly::potential_energy(const Tensor &GC, const Tensor &RGC) const
    {
        TORCH_CHECK_VALUE(m_device_reference.defined(), "Initialize the assembly before computing energy");
        const auto coordinates = GC.to(m_device);
        const auto fields = RGC.defined() ? _RGC_fields(RGC.to(m_device)) : _GC2RGC(coordinates);
        return (_total_Potential_Energy(fields) + coordinates.narrow(0, 0, 0).sum()).to(GC.device());
    }

    Tensor Assembly::assemble_force(const Tensor &GC, const Tensor &RGC) const
    {
        TORCH_CHECK_VALUE(m_device_reference.defined(), "Initialize the assembly before assembling forces");
        const auto fields = RGC.defined() ? _RGC_fields(RGC.to(m_device)) : _GC2RGC(GC.to(m_device));
        auto [force, indices, values] = _assemble_generalized_Matrix(fields, true);
        auto [residual, reduced_indices, reduced_values] = _assemble_reduced_Matrix(fields, std::move(force), {}, {});
        return (residual + GC.narrow(0, 0, 0).sum().to(residual.device())).to(GC.device());
    }

    std::tuple<Tensor, Tensor, Tensor> Assembly::assemble_Stiffness_Matrix(const Tensor &GC, const Tensor &RGC) const
    {
        TORCH_CHECK_VALUE(m_device_reference.defined(), "Initialize the assembly before assembling stiffness");
        const auto fields = RGC.defined() ? _RGC_fields(RGC.to(m_device)) : _GC2RGC(GC.to(m_device));
        auto [force, indices, values] = _assemble_generalized_Matrix(fields, false);
        return _assemble_reduced_Matrix(fields, std::move(force), std::move(indices), std::move(values));
    }

    Tensor Assembly::displacement(const Tensor &p_generalized_coordinates) const
    {
        const auto RGC = _GC2RGC(p_generalized_coordinates);
        const auto instances = reference_point_RGC_index(0);
        std::vector<Tensor> nodal(RGC.begin(), RGC.begin() + instances);
        return nodal.empty() ? p_generalized_coordinates.new_empty({0, 3}) : at::cat(nodal);
    }

    void Assembly::_initialize_enabled_objects()
    {
        std::vector<std::string> constraint_names;
        std::vector<Tensor> read_indices;
        std::vector<Tensor> write_indices;
        for (const auto &[constraint_name, constraint] : _constraints->entries())
        {
            if (!is_enabled(*constraint))
                continue;
            initialize_condition(*constraint, *this);
            constraint_names.push_back(constraint_name);
            read_indices.push_back(couple_dofs(*constraint, _RGC_list_indexStart, true));
            write_indices.push_back(couple_dofs(*constraint, _RGC_list_indexStart, false));
        }
        std::vector<std::string> boundary_names;
        for (const auto &[name, boundary] : _boundarys->entries())
            if (is_enabled(*boundary))
            {
                initialize_condition(*boundary, *this);
                boundary_names.push_back(name);
            }
        _constraints_forward = _build_constraint_execution_plan(constraint_names, read_indices, write_indices);
        _boundarys_enabled = std::move(boundary_names);
    }

    bool Assembly::is_enabled(const DefinitionFields &p_object)
    {
        return p_object.get_object_field(ObjectMembers::enabled).value_or(true);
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

    void Assembly::define_required_DoFs()
    {
        if (_RGC_list_indexStart.empty())
        {
            _RGC_size.clear();
            _RGC_list_indexStart.assign(1, 0);
            const auto &mesh = placed_mesh();
            const auto add_instance = [&](int64_t node_count) {
                _RGC_size.push_back({node_count, 3});
                _RGC_list_indexStart.push_back(_RGC_list_indexStart.back() + 3 * node_count);
            };
            if (mesh.m_instance_order.empty() && !mesh.m_name.empty())
                add_instance(static_cast<int64_t>(mesh.m_nodes.size()));
            else
                for (const auto &name : mesh.m_instance_order)
                    add_instance(static_cast<int64_t>(mesh.m_instance_sizes.at(name)));
            for (size_t rp_index = 0; rp_index < m_reference_points.size(); ++rp_index)
            {
                _RGC_size.push_back({6});
                _RGC_list_indexStart.push_back(_RGC_list_indexStart.back() + 6);
            }
        }
        const auto &mesh = placed_mesh();
        const auto nodes = mesh.m_nodes.size();
        const auto references = m_reference_points.size();
        const auto full_size = _RGC_list_indexStart.back();
        TORCH_CHECK_VALUE(full_size <= std::numeric_limits<int>::max(),
                          "Reduced coordinate count exceeds 32-bit indexing");
        std::vector<bool> active(full_size, false);
        for (const auto &[name, cells] : mesh.m_cells)
            if (block_enabled(name))
                for (const int node : cells)
                    std::fill_n(active.begin() + 3 * node, 3, true);
        for (const auto &[name, load] : m_loads)
            load->mark_dofs(mesh, active);

        std::vector<int> owners(nodes, -1), fixed_nodes(nodes), fixed_references(references);
        for (auto &constraint : m_constraints)
        {
            constraint.assign_owners(*this, references, owners);
            constraint.initialize(*this);
        }
        for (const auto &[name, boundary] : m_boundaries)
            boundary->apply(*this, fixed_nodes, fixed_references);

        std::vector<int64_t> fixed_coupled_dofs;
        for (size_t node = 0; node < nodes; ++node)
        {
            const auto owner = owners[node];
            if (owner >= 0)
            {
                std::fill_n(active.begin() + 3 * nodes + 6 * owner, 6, true);
                std::fill_n(active.begin() + 3 * node, 3, false);
            }
            for (int axis = 0; axis < 3; ++axis)
                if (fixed_nodes[node] & (1 << axis))
                {
                    active[3 * node + axis] = false;
                    if (owner >= 0)
                        fixed_coupled_dofs.push_back(3 * node + axis);
                }
        }
        for (size_t rp = 0; rp < references; ++rp)
            for (int axis = 0; axis < 6; ++axis)
                if (fixed_references[rp] & (1 << axis))
                    active[3 * nodes + 6 * rp + axis] = false;

        std::vector<int64_t> retained, full_to_reduced(full_size, -1);
        _GC_list_indexStart.assign(1, 0);
        for (size_t block = 0; block < _RGC_size.size(); ++block)
        {
            for (auto dof = _RGC_list_indexStart[block]; dof < _RGC_list_indexStart[block + 1]; ++dof)
                if (active[dof])
                {
                    full_to_reduced[dof] = retained.size();
                    retained.push_back(dof);
                }
            _GC_list_indexStart.push_back(retained.size());
        }
        _RGC_to_GC = at::tensor(full_to_reduced, at::kLong);
        _RGC_remain_index = _RGC_fields(_RGC_to_GC.ge(0));
        _RGC_remain_index_flatten = at::tensor(retained, at::kLong);
        _fixed_coupled_dofs = at::tensor(fixed_coupled_dofs, at::kLong);
    }

    void Assembly::_initialize_placed_model()
    {
        // Place the part meshes before remapping their local index tables.
        MeshBuilder mesh_builder;
        const auto instance_definitions = _instances->entries();
        std::vector<Tensor> placed_node_fields;
        for (const auto &[name, instance] : instance_definitions)
        {
            const auto part = _parts->get(instance->get_field(&InstanceMembers::m_part_name).value());
            const auto reference_nodes = instance_coordinates(*instance, *part).to(at::kDouble).contiguous();
            const std::span coordinates(reference_nodes.const_data_ptr<double>(),
                                        static_cast<size_t>(reference_nodes.numel()));
            mesh_builder.add_instance(name, coordinates);
            placed_node_fields.push_back(reference_nodes);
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
        if (!placed_node_fields.empty())
            compiled_assembly.m_placed_nodes = at::cat(placed_node_fields);
        _copy_part_placements(compiled_assembly);
        apply_materials(compiled_assembly);
        std::map<std::string, int> reference_indices;
        for (const auto &[name, definition] : _instances->entries())
            if (!is_enabled(*definition))
                compiled_assembly.m_disabled_instances.insert(name);
        for (const auto &[name, definition] : _reference_points->entries())
        {
            const auto node = definition->get_field(&ReferencePointMembers::m_node).value();
            reference_indices[name] = compiled_assembly.add_reference_point({node, name});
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
        m_placed_mesh = std::move(compiled_assembly.m_placed_mesh);
        m_placed_nodes = std::move(compiled_assembly.m_placed_nodes);
        m_disabled_instances = std::move(compiled_assembly.m_disabled_instances);
        m_loads = std::move(compiled_assembly.m_loads);
        m_boundaries = std::move(compiled_assembly.m_boundaries);
        m_reference_points = std::move(compiled_assembly.m_reference_points);
        m_constraints = std::move(compiled_assembly.m_constraints);
        m_work_conditions = std::move(compiled_assembly.m_work_conditions);
        m_material_overrides = std::move(compiled_assembly.m_material_overrides);
        m_part_nodes = std::move(compiled_assembly.m_part_nodes);
        m_placed_instances = std::move(compiled_assembly.m_placed_instances);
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

    void Assembly::_copy_part_placements(Assembly &p_assembly) const
    {
        p_assembly.invalidate_part_geometry();
        for (const auto &[name, object] : _instances->entries())
        {
            const auto part_name = object->get_field(&InstanceMembers::m_part_name).value();
            if (!p_assembly.m_part_nodes.contains(part_name))
            {
                const auto nodes = _parts->get(part_name)->get_field(&PartMembers::m_nodes).value();
                p_assembly.m_part_nodes.emplace(part_name, nodes.clone());
            }
            const auto translation = object->get_field(&InstanceMembers::m_translation);
            const auto rotation = object->get_field(&InstanceMembers::m_rotation);
            p_assembly.m_placed_instances.try_emplace(
                name, part_name,
                translation ? std::optional{translation->clone()} : std::nullopt,
                rotation ? std::optional{rotation->clone()} : std::nullopt);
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
            p_snapshot.add_load(p_name, std::make_shared<Pressure>(
                                            p_definition.get_field(&SelectionMembers::m_instance_name).value(),
                                            p_definition.get_field(&LoadMembers::m_surface_set).value(),
                                            parameters));
            break;
        case LoadKind::body_force:
            p_snapshot.add_load(p_name, std::make_shared<BodyForce>(
                                            p_definition.get_field(&BodyForceMembers::m_instance_name).value(),
                                            p_definition.get_field(&BodyForceMembers::m_element_name).value(),
                                            parameters));
            break;
        case LoadKind::penalty_dof:
        {
            const auto name = p_definition.get_field(&PenaltyDoFMembers::m_object_name).value();
            const auto target = resolve(p_definition.get_field(&PenaltyDoFMembers::m_object_type).value(), name);
            TORCH_CHECK_VALUE(target == "instance" || target == "rp", "Penalty target has no coordinate block");
            const auto local_dof = p_definition.get_field(&PenaltyDoFMembers::m_local_dof).value();
            if (target == "rp")
                p_snapshot.add_load(p_name, std::make_shared<Penalty_DoF>(reference_index(name), local_dof, parameters));
            else
                p_snapshot.add_load(p_name, std::make_shared<Penalty_DoF>(name, local_dof, parameters));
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
                p_snapshot.add_load(p_name, std::make_shared<Concentrate_Force>(reference, parameters));
            else if (*kind == LoadKind::moment)
                p_snapshot.add_load(p_name, std::make_shared<Moment>(reference, parameters));
            else if (*kind == LoadKind::spring_rp_point)
                p_snapshot.add_load(p_name, std::make_shared<Spring_RP_Point>(reference, parameters));
            else
            {
                const auto second = reference_index(p_definition.get_field(&SelectionMembers::m_second_rp_name).value());
                if (*kind == LoadKind::spring_rp_rp)
                    p_snapshot.add_load(p_name, std::make_shared<Spring_RP_RP>(reference, second, parameters));
                else if (*kind == LoadKind::single_dof_joint)
                    p_snapshot.add_load(p_name, std::make_shared<SingleDoFJoint>(reference, second, parameters));
                else
                    p_snapshot.add_load(p_name, std::make_shared<SphericalJoint>(reference, second, parameters));
            }
            break;
        }
        case LoadKind::contact:
            p_snapshot.add_load(p_name, std::make_shared<Contact>(
                                            p_definition.get("instance_name1").toStringRef(),
                                            p_definition.get("instance_name2").toStringRef(),
                                            p_definition.get("surface_name1").toStringRef(),
                                            p_definition.get("surface_name2").toStringRef(), parameters,
                                            p_definition.get("mesh_size").toDouble(),
                                            p_definition.get("pair_batch_size").toInt()));
            break;
        case LoadKind::contact_self:
            p_snapshot.add_load(p_name, std::make_shared<ContactSelf>(
                                            p_definition.get("instance_name").toStringRef(),
                                            p_definition.get("surface_name").toStringRef(),
                                            p_definition.get("_ignore_min_normal").toDouble(),
                                            p_definition.get("_ignore_max_normal").toDouble(),
                                            p_definition.get("_initial_detact_ratio").toDouble(), parameters,
                                            p_definition.get("mesh_size").toDouble(),
                                            p_definition.get("pair_batch_size").toInt()));
            break;
        }
    }

    void Assembly::_initialize_evaluation(bool p_with_tangent)
    {
        m_device_reference.reset();
        const auto &mesh = placed_mesh();
        const auto device_nodes = placed_nodes().to(m_device);
        m_device_reference = device_nodes;
        _instances_enabled.clear();
        _loads_enabled.clear();
        _loads_enabled.reserve(m_loads.size());

        const auto &instances = mesh.m_instance_order;
        const bool unqualified_instance = instances.empty() && !mesh.m_name.empty();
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
            if (placement != m_placed_instances.end())
            {
                auto instance = placement->second;
                auto [entry, added] = parts.try_emplace(instance.part_name);
                if (added)
                    entry->second = _initialize_part(
                        name, first_node, m_part_nodes.at(instance.part_name).to(instance_reference), p_with_tangent);
                instance.initialize(entry->second, RGC_index, first_node);
                _instances_enabled.push_back(std::move(instance));
            }
            else
            {
                auto part = _initialize_part(name, first_node, instance_reference, p_with_tangent);
                _instances_enabled.emplace_back(name).initialize(std::move(part), RGC_index, first_node);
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
        for (const auto &[name, prescribed] : m_loads)
        {
            auto load = prescribed->clone();
            load->initialize(*this);
            load->set_parameters(load->parameters().to(m_device));
            m_work_conditions.load_enabled.emplace(name, true);
            auto value = load->parameters().detach().cpu().clone();
            const auto [position, added] = load_positions.try_emplace(name, named_loads.size());
            if (added)
                named_loads.emplace_back(name, std::move(value));
            else
                named_loads[position->second].second = std::move(value);
            _loads_enabled.push_back(std::move(load));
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

    at::Tensor Assembly::parameters() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, obj] : _loads->entries())
            if (is_enabled(*obj))
                fields.push_back(obj->get_field(&LoadMembers::m_parameter_storage).value().reshape({-1}));
        return fields.empty() ? at::empty({0}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }

    std::vector<Tensor> Assembly::_RGC_fields(const Tensor &RGC_flat) const
    {
        TORCH_CHECK_VALUE(RGC_flat.dim() == 1 && RGC_flat.numel() == _RGC_list_indexStart.back(),
                          "Invalid redundant coordinate vector");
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

    std::tuple<Tensor, Tensor, Tensor> Assembly::_assemble_generalized_Matrix(at::TensorList RGC,
                                                                              bool if_onlyforce) const
    {
        auto force = m_device_reference.new_zeros({_RGC_list_indexStart.back()});
        std::vector<Tensor> tangent_indices, tangent_values;
        const auto add_response = [&](const std::vector<Tensor> &p_entries, double p_sign) {
            if (p_entries.empty())
                return;
            force.index_add_(0, p_entries[0].to(m_device), p_sign * p_entries[1]);
            if (!if_onlyforce && p_entries[3].numel())
            {
                tangent_indices.push_back(p_entries[2].to(m_device));
                tangent_values.push_back(p_sign * p_entries[3]);
            }
        };
        for (const auto &instance : _instances_enabled)
            add_response(instance.structural_stiffness(RGC, if_onlyforce), 1.);
        for (const auto &load : _loads_enabled)
            add_response(load->get_stiffness(RGC, if_onlyforce), -1.);
        if (if_onlyforce)
            return {force, {}, {}};

        auto indices = tangent_indices.empty() ? at::empty({2, 0}, force.options().dtype(at::kLong))
                                               : at::cat(tangent_indices, 1);
        auto values = tangent_values.empty() ? force.new_empty({0}) : at::cat(tangent_values);
        return {force, std::move(indices), std::move(values)};
    }

    std::tuple<Tensor, Tensor, Tensor> Assembly::_assemble_reduced_Matrix(
        at::TensorList RGC, Tensor R, Tensor K_indices, Tensor K_values) const
    {
        const bool if_onlyforce = !K_values.defined();
        if (_fixed_coupled_dofs.numel())
        {
            const auto fixed = _fixed_coupled_dofs.to(R.device());
            R = R.index_fill(0, fixed, 0);
            if (!if_onlyforce)
            {
                const auto free = at::ones_like(R, R.options().dtype(at::kBool)).index_fill(0, fixed, false);
                const auto kept = at::nonzero(free.index_select(0, K_indices.flatten())
                                                          .view_as(K_indices).all(0)).flatten();
                K_indices = K_indices.index_select(1, kept);
                K_values = K_values.index_select(0, kept);
            }
        }

        for (auto constraint = m_constraints.rbegin(); constraint != m_constraints.rend(); ++constraint)
        {
            const auto [force, indices, values] =
                constraint->modify_R_K(RGC, R, if_onlyforce ? std::nullopt : std::optional{K_indices},
                                       if_onlyforce ? std::nullopt : std::optional{K_values}, if_onlyforce);
            R = R + force;
            if (!if_onlyforce)
            {
                K_indices = at::cat({K_indices, indices}, 1);
                K_values = at::cat({K_values, values});
            }
        }
        const auto residual = R.index_select(0, _RGC_remain_index_flatten.to(R.device()));
        if (if_onlyforce)
            return {residual, {}, {}};

        const auto reduced = _RGC_to_GC.to(R.device()).index_select(0, K_indices.flatten()).view_as(K_indices);
        const auto kept = at::nonzero(reduced.ge(0).all(0)).flatten();
        return {residual, reduced.index_select(1, kept), K_values.index_select(0, kept)};
    }

    Tensor Assembly::_total_Potential_Energy(at::TensorList RGC) const
    {
        auto energy = m_device_reference.new_zeros({});
        for (const auto &ins : _instances_enabled)
            energy = energy + ins.potential_energy(RGC);
        for (const auto &load : _loads_enabled)
        {
            const auto work = load->get_potential_energy(RGC);
            if (work.defined())
                energy = energy - work;
        }
        return energy;
    }

} // namespace torchfea
