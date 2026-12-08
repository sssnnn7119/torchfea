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
    Serializable::Fields Assembly::_serialize() const
    {
        const auto registry = [](const c10::intrusive_ptr<DefinitionRegistry> &p_objects) -> c10::IValue {
            c10::impl::GenericDict objects(c10::StringType::get(), c10::AnyType::get());
            for (const auto &[name, object] : p_objects->entries())
                objects.insert(name, Serializable::_serialize_obj(object->_serialize()));
            return objects;
        };
        return {{"_parts", registry(this->m_parts)}, {"_instances", registry(this->m_instances)},
                {"_loads", registry(this->m_loads)}, {"_constraints", registry(this->m_constraints)},
                {"_boundarys", registry(this->m_boundarys)}, {"_reference_points", registry(this->m_reference_points)}};
    }

    std::string Assembly::resolve(const std::string &p_kind, const std::string &p_name) const
    {
        const std::pair<std::string_view, const DefinitionRegistry *> namespaces[] = {
            {"boundary", this->m_boundarys.get()}, {"constraint", this->m_constraints.get()}, {"instance", this->m_instances.get()},
            {"load", this->m_loads.get()}, {"rp", this->m_reference_points.get()}, {"part", this->m_parts.get()},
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
        for (const auto &objects : {this->m_parts, this->m_instances, this->m_loads, this->m_constraints, this->m_boundarys, this->m_reference_points})
            objects->sort();
        this->link_instance_parts();

        const DefinitionRegistry *object_registries[] = {
            this->m_instances.get(), this->m_reference_points.get(), this->m_loads.get(), this->m_constraints.get(), this->m_boundarys.get(),
        };
        std::vector<int64_t> offsets{0};
        std::vector<Tensor> coordinate_blocks;
        std::vector<std::vector<int64_t>> RGC_size;
        for (const auto *objects : object_registries)
            for (const auto &[name, definition] : objects->entries())
            {
                std::vector<int64_t> block_shape;
                if (objects == this->m_instances.get())
                {
                    const auto part = definition->get_field(&InstanceMembers::m_part).value();
                    block_shape = part->get_field(&PartMembers::m_nodes).value().sizes().vec();
                    definition->set_object_field(ObjectMembers::m_RGC_requirements, std::optional{block_shape});
                }
                else
                    block_shape = definition->get_object_field(ObjectMembers::m_RGC_requirements).value();

                auto coordinates = at::zeros(block_shape, at::TensorOptions().device(at::kCPU).dtype(at::kDouble));
                if (objects == this->m_reference_points.get())
                    coordinates[-1] = 1e-5;
                definition->set_RGC_index(static_cast<int64_t>(coordinate_blocks.size()));
                offsets.push_back(offsets.back() + coordinates.numel());
                coordinate_blocks.push_back(std::move(coordinates));
                RGC_size.push_back(std::move(block_shape));
            }
        this->m_RGC_list_indexStart = std::move(offsets);
        this->m_RGC = std::move(coordinate_blocks);
        this->m_RGC_size = std::move(RGC_size);
        this->m_RGC_to_GC.reset();

        for (const auto &[name, part] : this->m_parts->entries())
            prepare_part(*part);
        for (const auto *objects : object_registries)
            for (const auto &[name, definition] : objects->entries())
                definition->initialize_object(*this);

        this->_initialize_enabled_objects();
        this->_initialize_placed_model();
        this->define_required_DoFs();
        this->_initialize_evaluation(true);
    }

    void Assembly::refresh_coordinates()
    {
        if (this->m_GC_list_indexStart.empty())
            return this->initialize();
        this->link_instance_parts();
        this->_initialize_enabled_objects();
        this->_initialize_placed_model();
        this->define_required_DoFs();
        this->_initialize_evaluation(true);
    }

    void Assembly::link_instance_parts()
    {
        std::vector<std::pair<c10::intrusive_ptr<DefinitionFields>,
                              c10::intrusive_ptr<DefinitionFields>>> bindings;
        for (const auto &[instance_name, instance] : this->m_instances->entries())
        {
            const auto part_name = instance->get_field(&InstanceMembers::m_part_name).value();
            bindings.emplace_back(instance, this->m_parts->get(part_name));
        }
        for (const auto &[instance, part] : bindings)
            instance->write(&InstanceMembers::m_part, part);
    }

    void Assembly::initialize_placed_mesh(bool p_with_tangent)
    {

        this->define_required_DoFs();
        this->_initialize_evaluation(p_with_tangent);
    }

    Assembly Assembly::snapshot(const std::optional<at::Tensor> &p_load_parameters) const
    {
        TORCH_CHECK_VALUE(this->m_RGC_to_GC.defined(), "Initialize the assembly before creating a solver snapshot");
        auto snapshot = this->analysis_copy();
        snapshot.m_work_conditions = this->get_work_conditions();
        snapshot.set_placed_nodes(this->nodes().to(at::kDouble).contiguous());
        this->_copy_part_placements(snapshot);
        for (auto &reference : snapshot.m_placed_reference_points)
        {
            const auto node = this->m_reference_points->get(reference.m_name)->get_field(&ReferencePointMembers::m_node).value();
            reference.m_node = node.to(at::kCPU, at::kDouble).reshape({3}).clone();
        }
        snapshot.set_load_parameters(p_load_parameters ? *p_load_parameters : this->parameters());
        this->apply_materials(snapshot);
        return snapshot;
    }

    Assembly Assembly::analysis_copy() const
    {
        Assembly result;
        result.m_device = this->m_device;
        result.m_placed_mesh = this->m_placed_mesh;
        result.m_placed_nodes = this->m_placed_nodes;
        result.m_node_set_changes = this->m_node_set_changes;
        result.m_disabled_instances = this->m_disabled_instances;
        result.m_material_overrides = this->m_material_overrides;
        for (const auto &[name, boundary] : this->m_boundaries)
            result.m_boundaries.emplace_back(name, boundary->clone());
        result.m_RGC_size = this->m_RGC_size;
        result.m_RGC_list_indexStart = this->m_RGC_list_indexStart;
        for (const auto &block : this->m_RGC)
            result.m_RGC.push_back(block.clone());
        if (this->m_GC.defined())
            result.m_GC = this->m_GC.clone();
        result.m_placed_reference_points = this->m_placed_reference_points;
        result.m_placed_constraints = this->m_placed_constraints;
        result.m_work_conditions = this->m_work_conditions;
        result.m_part_nodes = this->m_part_nodes;
        result.m_placed_instances = this->m_placed_instances;
        result.m_placed_loads.reserve(this->m_placed_loads.size());
        for (const auto &[name, load] : this->m_placed_loads)
        {
            auto copy = load->clone();
            copy->set_parameters(load->parameters().clone());
            result.m_placed_loads.emplace_back(name, std::move(copy));
        }
        return result;
    }

    std::tuple<at::Tensor, at::Tensor> Assembly::variables() const
    {
        return {this->nodes(), this->parameters()};
    }

    at::Tensor Assembly::generalized_coordinates() const
    {
        TORCH_CHECK_VALUE(this->m_GC.defined(), "Initialize the assembly before reading its coordinates");
        return this->m_GC;
    }

    void Assembly::set_generalized_coordinates(const at::Tensor &p_GC)
    {
        const at::NoGradGuard no_grad;
        this->m_RGC = this->_GC2RGC(p_GC);
        this->m_GC = p_GC.detach().clone();
    }

    std::vector<at::Tensor> Assembly::_GC2RGC(const at::Tensor &p_GC) const
    {
        TORCH_CHECK_VALUE(this->m_RGC_to_GC.defined() && p_GC.dim() == 1 && p_GC.numel() == this->size(),
                          "Invalid generalized coordinate count");
        std::vector<Tensor> RGC;
        for (size_t i = 0; i < this->m_RGC_remain_index.size(); ++i)
        {
            auto block = p_GC.new_zeros(this->m_RGC_size[i]);
            block.index_put_({this->m_RGC_remain_index[i].to(p_GC.device())},
                             p_GC.slice(0, this->m_GC_list_indexStart[i], this->m_GC_list_indexStart[i + 1]));
            RGC.push_back(std::move(block));
        }
        for (const auto &c : this->m_placed_constraints)
            RGC = c.modify_RGC(std::move(RGC));
        for (const auto &[name, b] : this->m_boundaries)
            RGC = b->modify_RGC(std::move(RGC));
        return RGC;
    }

    at::Tensor Assembly::_RGC2GC(const std::vector<at::Tensor> &p_RGC) const
    {
        TORCH_CHECK_VALUE(p_RGC.size() == this->m_RGC_remain_index.size(), "Invalid redundant coordinate block count");
        std::vector<Tensor> GC;
        for (size_t i = 0; i < p_RGC.size(); ++i)
            GC.push_back(p_RGC[i].index({this->m_RGC_remain_index[i].to(p_RGC[i].device())}).flatten());
        return GC.empty() ? at::empty({0}, at::TensorOptions().dtype(at::kDouble).device(this->m_device)) : at::cat(GC);
    }

    std::vector<at::Tensor> Assembly::retained_dofs() const
    {
        TORCH_CHECK_VALUE(this->m_RGC_to_GC.defined(), "Initialize the assembly before reading its coordinate mask");
        return this->m_RGC_remain_index;
    }

    int Assembly::size() const
    {
        TORCH_CHECK_VALUE(this->m_RGC_to_GC.defined(), "Initialize the assembly before reading its coordinates");
        return static_cast<int>(this->m_RGC_remain_index_flatten.sum().item<int64_t>());
    }

    int64_t Assembly::instance_RGC_index(const std::string &p_instance_name) const
    {
        const auto &mesh = this->placed_mesh();
        if (mesh.m_instance_order.empty() && mesh.m_name == p_instance_name && !p_instance_name.empty())
            return 0;
        const auto instance = std::ranges::find(mesh.m_instance_order, p_instance_name);
        if (instance == mesh.m_instance_order.end())
            throw std::out_of_range("Unknown instance " + p_instance_name);
        return std::distance(mesh.m_instance_order.begin(), instance);
    }

    int64_t Assembly::reference_point_RGC_index(int64_t p_rp_index) const
    {
        const auto &mesh = this->placed_mesh();
        const auto instance_count = mesh.m_instance_order.empty()
                                        ? static_cast<size_t>(!mesh.m_name.empty())
                                        : mesh.m_instance_order.size();
        return static_cast<int64_t>(instance_count) + p_rp_index;
    }

    Tensor Assembly::placed_nodes() const
    {
        TORCH_CHECK_VALUE(this->m_placed_mesh, "The assembly has no placed mesh");
        return this->m_placed_nodes.defined() ? this->m_placed_nodes : points(this->m_placed_mesh->m_nodes);
    }

    void Assembly::set_placed_nodes(Tensor p_nodes)
    {
        TORCH_CHECK_VALUE(this->m_placed_mesh && p_nodes.device().is_cpu() && p_nodes.scalar_type() == at::kDouble &&
                              p_nodes.sizes() == at::IntArrayRef({static_cast<int64_t>(this->m_placed_mesh->m_nodes.size()), 3}),
                          "Expected CPU float64 coordinates matching the placed mesh");
        p_nodes = p_nodes.contiguous();
        auto mesh = std::make_shared<PlacedMesh>(*this->m_placed_mesh);
        const auto rows = p_nodes.accessor<double, 2>();
        for (size_t node = 0; node < mesh->m_nodes.size(); ++node)
            for (int axis = 0; axis < 3; ++axis)
                mesh->m_nodes[node][axis] = rows[node][axis];
        this->m_placed_mesh = std::move(mesh);
        this->m_placed_nodes = std::move(p_nodes);
        this->m_RGC_to_GC.reset();
        this->m_device_reference.reset();
        this->invalidate_part_geometry();
    }

    std::optional<std::reference_wrapper<const std::vector<int>>>
    Assembly::node_set(const std::string &p_key) const
    {
        const auto change = this->m_node_set_changes.find(p_key);
        if (change != this->m_node_set_changes.end())
            return change->second ? std::optional{std::cref(*change->second)} : std::nullopt;
        const auto found = this->m_placed_mesh->m_node_sets.find(p_key);
        return found == this->m_placed_mesh->m_node_sets.end() ? std::nullopt : std::optional{std::cref(found->second)};
    }

    const std::vector<int> &Assembly::require_node_set(const std::string &p_instance,
                                                              const std::string &p_node_set) const
    {
        if (!this->m_placed_mesh)
            throw std::invalid_argument("The assembly has no placed mesh");
        const auto nodes = this->node_set(this->m_placed_mesh->table_name(p_instance, p_node_set));
        if (!nodes)
            throw std::invalid_argument("Unknown instance or node set: " + p_instance + "/" + p_node_set);
        return nodes->get();
    }

    bool Assembly::block_enabled(const std::string &p_block) const
    {
        const auto &owners = this->m_placed_mesh->m_block_instances;
        return this->m_disabled_instances.empty() ||
               !this->m_disabled_instances.contains(owners.empty() ? this->m_placed_mesh->m_name : owners.at(p_block));
    }

    void Assembly::invalidate_part_material(const std::string &p_block)
    {
        const auto instance = this->m_placed_mesh->m_block_instances.find(p_block);
        if (instance != this->m_placed_mesh->m_block_instances.end())
            this->m_placed_instances.erase(instance->second);
    }

    void Assembly::invalidate_part_geometry()
    {
        this->m_placed_instances.clear();
        this->m_part_nodes.clear();
    }

    int Assembly::add_reference_point(ReferencePoint p_reference)
    {
        if (this->m_placed_reference_points.size() >= INT32_MAX ||
            !p_reference.m_node.isfinite().all().item<bool>())
        {
            throw std::invalid_argument("Invalid reference point");
        }
        this->m_placed_reference_points.push_back(std::move(p_reference));
        return static_cast<int>(this->m_placed_reference_points.size() - 1);
    }

    void Assembly::add_constraint(Couple p_constraint)
    {
        this->require_node_set(p_constraint.m_instance_name, p_constraint.m_set_nodes_name);
        if (p_constraint.m_reference_point < 0 ||
            static_cast<size_t>(p_constraint.m_reference_point) >= this->m_placed_reference_points.size())
        {
            throw std::invalid_argument("Unknown reference point for coupling");
        }
        this->m_placed_constraints.push_back(std::move(p_constraint));
    }

    void Assembly::add_load(std::string p_name, std::shared_ptr<const BaseLoad> p_load)
    {
        if (!this->m_placed_mesh || !p_load)
            throw std::invalid_argument("Invalid load");
        const auto values = p_load->values();
        if (values.size() != torchfea::load_parameter_count(p_load->kind()) ||
            !std::all_of(values.begin(), values.end(),
                         [](double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Invalid load parameters");
        p_load->validate_target(*this->m_placed_mesh, this->m_placed_reference_points.size());
        if (p_name.empty() || std::ranges::any_of(this->m_placed_loads, [&](const auto &p_entry) {
                return p_entry.first == p_name;
            }))
            throw std::invalid_argument("Empty or duplicate load name");
        this->m_placed_loads.emplace_back(std::move(p_name), std::move(p_load));
    }

    WorkCondition Assembly::get_work_conditions() const
    {
        const auto flags = [](const DefinitionRegistry &p_objects) {
            WorkCondition::Flags result;
            for (const auto &[name, obj] : p_objects.entries())
                result.emplace(name, Assembly::is_enabled(*obj));
            return result;
        };
        WorkCondition result;
        result.m_ins_enabled = flags(*this->m_instances);
        result.m_load_enabled = flags(*this->m_loads);
        result.m_constraint_enabled = flags(*this->m_constraints);
        result.m_boundary_enabled = flags(*this->m_boundarys);
        for (const auto &[name, obj] : this->m_loads->entries())
            result.m_load_info.emplace_back(name, obj->load_parameters().detach().reshape({-1}).clone());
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
                if (Assembly::is_enabled(*obj) != enabled)
                    flags.emplace_back(std::move(obj), enabled);
            }
        };
        collect(*this->m_instances, p_conditions.m_ins_enabled);
        collect(*this->m_loads, p_conditions.m_load_enabled);
        collect(*this->m_constraints, p_conditions.m_constraint_enabled);
        collect(*this->m_boundarys, p_conditions.m_boundary_enabled);
        for (const auto &[name, value] : p_conditions.m_load_info)
            parameters.emplace_back(this->m_loads->get(name), value.reshape({-1}));
        for (auto &[object, flag] : flags)
            object->set_object_field(ObjectMembers::m_enabled, std::optional{flag});
        for (auto &[object, value] : parameters)
            object->write(&LoadMembers::m_parameter_storage, std::move(value));
        return !flags.empty();
    }

    void Assembly::set_load_factor(double p_factor)
    {
        for (const auto &load : this->m_loads_enabled)
            if (const auto continuous = std::dynamic_pointer_cast<ContinuousLoad>(load))
                continuous->continuation_factor(p_factor);
    }

    size_t Assembly::load_parameter_count() const
    {
        size_t count = 0;
        for (const auto &[name, load] : this->m_placed_loads)
            count += load->parameters().numel();
        return count;
    }

    std::vector<double> Assembly::load_parameters() const
    {
        std::vector<double> values;
        for (const auto &[name, load] : this->m_placed_loads)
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
                              values.numel() == static_cast<int64_t>(this->load_parameter_count()) &&
                              at::isfinite(values).all().item<bool>(),
                          "Invalid assembly load parameters");
        auto updated = this->m_placed_loads;
        int64_t offset = 0;
        for (auto &[name, load] : updated)
        {
            const auto count = load->parameters().numel();
            auto copy = load->clone();
            copy->set_parameters(values.narrow(0, offset, count).clone());
            load = std::move(copy);
            offset += count;
        }
        this->m_placed_loads = std::move(updated);
        this->m_device_reference.reset();
    }

    void Assembly::set_load_parameters(size_t p_index, Tensor p_parameters)
    {
        auto &load = this->m_placed_loads.at(p_index).second;
        auto copy = load->clone();
        copy->set_parameters(std::move(p_parameters));
        load = std::move(copy);
        this->m_device_reference.reset();
    }

    Tensor Assembly::potential_energy(const Tensor &p_GC, const Tensor &p_RGC) const
    {
        TORCH_CHECK_VALUE(this->m_device_reference.defined(), "Initialize the assembly before computing energy");
        const auto coordinates = p_GC.to(this->m_device);
        const auto fields = p_RGC.defined() ? this->_RGC_fields(p_RGC.to(this->m_device)) : this->_GC2RGC(coordinates);
        return (this->_total_Potential_Energy(fields) + coordinates.narrow(0, 0, 0).sum()).to(p_GC.device());
    }

    Tensor Assembly::assemble_force(const Tensor &p_GC, const Tensor &p_RGC) const
    {
        TORCH_CHECK_VALUE(this->m_device_reference.defined(), "Initialize the assembly before assembling forces");
        const auto fields = p_RGC.defined() ? this->_RGC_fields(p_RGC.to(this->m_device)) : this->_GC2RGC(p_GC.to(this->m_device));
        auto [force, indices, values] = this->_assemble_generalized_Matrix(fields, true);
        auto [residual, reduced_indices, reduced_values] = this->_assemble_reduced_Matrix(fields, std::move(force), {}, {});
        return (residual + p_GC.narrow(0, 0, 0).sum().to(residual.device())).to(p_GC.device());
    }

    std::tuple<Tensor, Tensor, Tensor> Assembly::assemble_Stiffness_Matrix(const Tensor &p_GC, const Tensor &p_RGC) const
    {
        TORCH_CHECK_VALUE(this->m_device_reference.defined(), "Initialize the assembly before assembling stiffness");
        const auto fields = p_RGC.defined() ? this->_RGC_fields(p_RGC.to(this->m_device)) : this->_GC2RGC(p_GC.to(this->m_device));
        auto [force, indices, values] = this->_assemble_generalized_Matrix(fields, false);
        return this->_assemble_reduced_Matrix(fields, std::move(force), std::move(indices), std::move(values));
    }

    Tensor Assembly::displacement(const Tensor &p_generalized_coordinates) const
    {
        const auto RGC = this->_GC2RGC(p_generalized_coordinates);
        const auto instances = this->reference_point_RGC_index(0);
        std::vector<Tensor> nodal(RGC.begin(), RGC.begin() + instances);
        return nodal.empty() ? p_generalized_coordinates.new_empty({0, 3}) : at::cat(nodal);
    }

    void Assembly::_initialize_enabled_objects()
    {
        std::vector<std::string> constraint_names;
        std::vector<Tensor> read_indices;
        std::vector<Tensor> write_indices;
        for (const auto &[constraint_name, constraint] : this->m_constraints->entries())
        {
            if (!Assembly::is_enabled(*constraint))
                continue;
            initialize_condition(*constraint, *this);
            constraint_names.push_back(constraint_name);
            read_indices.push_back(couple_dofs(*constraint, this->m_RGC_list_indexStart, true));
            write_indices.push_back(couple_dofs(*constraint, this->m_RGC_list_indexStart, false));
        }
        std::vector<std::string> boundary_names;
        for (const auto &[name, boundary] : this->m_boundarys->entries())
            if (Assembly::is_enabled(*boundary))
            {
                initialize_condition(*boundary, *this);
                boundary_names.push_back(name);
            }
        this->m_constraints_forward = Assembly::_build_constraint_execution_plan(constraint_names, read_indices, write_indices);
        this->m_boundarys_enabled = std::move(boundary_names);
    }

    bool Assembly::is_enabled(const DefinitionFields &p_object)
    {
        return p_object.get_object_field(ObjectMembers::m_enabled).value_or(true);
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
        if (this->m_RGC_list_indexStart.empty())
        {
            this->m_RGC_size.clear();
            this->m_RGC_list_indexStart.assign(1, 0);
            const auto &mesh = this->placed_mesh();
            const auto add_instance = [&](int64_t p_node_count) {
                this->m_RGC_size.push_back({p_node_count, 3});
                this->m_RGC_list_indexStart.push_back(this->m_RGC_list_indexStart.back() + 3 * p_node_count);
            };
            if (mesh.m_instance_order.empty() && !mesh.m_name.empty())
                add_instance(static_cast<int64_t>(mesh.m_nodes.size()));
            else
                for (const auto &name : mesh.m_instance_order)
                    add_instance(static_cast<int64_t>(mesh.m_instance_sizes.at(name)));
            for (size_t rp_index = 0; rp_index < this->m_placed_reference_points.size(); ++rp_index)
            {
                this->m_RGC_size.push_back({6});
                this->m_RGC_list_indexStart.push_back(this->m_RGC_list_indexStart.back() + 6);
            }
        }
        const auto &mesh = this->placed_mesh();
        const auto references = this->m_placed_reference_points.size();
        const auto full_size = this->m_RGC_list_indexStart.back();
        TORCH_CHECK_VALUE(full_size <= std::numeric_limits<int>::max(),
                          "Reduced coordinate count exceeds 32-bit indexing");
        std::vector<bool> active(full_size, false);
        for (const auto &[name, cells] : mesh.m_cells)
            if (this->block_enabled(name))
                for (const int node : cells)
                    std::fill_n(active.begin() + 3 * node, 3, true);
        for (const auto &[name, load] : this->m_placed_loads)
            load->mark_dofs(mesh, active);

        this->m_RGC_remain_index = this->_RGC_fields(at::tensor(std::vector<uint8_t>(active.begin(), active.end()), at::kByte).to(at::kBool));
        for (auto &c : this->m_placed_constraints)
            c.initialize(*this);
        for (auto c = this->m_placed_constraints.rbegin(); c != this->m_placed_constraints.rend(); ++c)
            this->m_RGC_remain_index = c->set_required_DoFs(std::move(this->m_RGC_remain_index));
        for (const auto &[name, b] : this->m_boundaries)
        {
            b->initialize(*this);
            this->m_RGC_remain_index = b->set_required_DoFs(std::move(this->m_RGC_remain_index));
        }
        std::vector<Tensor> masks;
        this->m_GC_list_indexStart.assign(1, 0);
        for (const auto &mask : this->m_RGC_remain_index)
        {
            masks.push_back(mask.flatten());
            this->m_GC_list_indexStart.push_back(this->m_GC_list_indexStart.back() + mask.sum().item<int64_t>());
        }
        this->m_RGC_remain_index_flatten = masks.empty() ? at::empty({0}, at::kBool) : at::cat(masks);
        const auto retained = at::nonzero(this->m_RGC_remain_index_flatten).flatten();
        this->m_RGC_to_GC = at::full({full_size}, -1, at::kLong)
                                .index_copy(0, retained, at::arange(retained.numel(), at::kLong));
        if (this->m_RGC.empty())
        {
            for (const auto &shape : this->m_RGC_size)
                this->m_RGC.push_back(at::zeros(shape, at::TensorOptions().dtype(at::kDouble).device(this->m_device)));
            for (size_t i = 0; i < references; ++i)
                this->m_RGC.at(this->reference_point_RGC_index(i))[-1] = 1e-5;
        }
        this->m_GC = this->_RGC2GC(this->m_RGC);
    }

    void Assembly::_initialize_placed_model()
    {
        // Place the part meshes before remapping their local index tables.
        MeshBuilder mesh_builder;
        const auto instance_definitions = this->m_instances->entries();
        std::vector<Tensor> placed_node_fields;
        for (const auto &[name, instance] : instance_definitions)
        {
            const auto part = this->m_parts->get(instance->get_field(&InstanceMembers::m_part_name).value());
            const auto reference_nodes = Assembly::instance_coordinates(*instance, *part).to(at::kDouble).contiguous();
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
            const auto part = this->m_parts->get(part_name);
            const auto blocks = part->get_field(&PartMembers::m_elems).value();
            for (const auto &key : blocks->names())
            {
                const auto block = blocks->get(key);
                Assembly::add_mesh_table(mesh_builder, instance_index, key, block->m_type,
                           block->get_field(&ElementMembers::m_connectivity).value());
            }
            for (const auto &set_name : part->index_names(&MeshSetsMembers::m_set_nodes))
                Assembly::add_mesh_table(mesh_builder, instance_index, set_name, "",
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
                    Assembly::add_mesh_table(mesh_builder, instance_index, key, surface_name(face.size(1)), face);
            ++instance_index;
        }

        // Register conditions against the placed mesh before defining independent coordinates.
        Assembly compiled_assembly;
        compiled_assembly.m_work_conditions = this->get_work_conditions();
        compiled_assembly.m_placed_mesh = std::make_shared<PlacedMesh>(std::move(mesh_builder).finish());
        if (!placed_node_fields.empty())
            compiled_assembly.m_placed_nodes = at::cat(placed_node_fields);
        this->_copy_part_placements(compiled_assembly);
        this->apply_materials(compiled_assembly);
        std::map<std::string, int> reference_indices;
        for (const auto &[name, definition] : this->m_instances->entries())
            if (!Assembly::is_enabled(*definition))
                compiled_assembly.m_disabled_instances.insert(name);
        for (const auto &[name, definition] : this->m_reference_points->entries())
        {
            const auto node = definition->get_field(&ReferencePointMembers::m_node).value();
            reference_indices[name] = compiled_assembly.add_reference_point({node, name});
        }
        for (const auto &[name, definition] : this->m_boundarys->entries())
            if (Assembly::is_enabled(*definition))
                compiled_assembly.m_boundaries.emplace_back(name, definition->boundary());
        for (const auto &name : this->m_constraints_forward)
        {
            const auto definition = this->m_constraints->get(name);
            const auto reference_name = definition->get_field(&SelectionMembers::m_rp_name).value();
            compiled_assembly.add_constraint(
                {definition->get_field(&SelectionMembers::m_instance_name).value(),
                 definition->get_field(&SelectionMembers::m_set_nodes_name).value(),
                 reference_indices.at(reference_name), name});
        }
        for (const auto &[name, definition] : this->m_loads->entries())
            if (Assembly::is_enabled(*definition))
                this->place_load(compiled_assembly, name, *definition);
        this->m_placed_mesh = std::move(compiled_assembly.m_placed_mesh);
        this->m_placed_nodes = std::move(compiled_assembly.m_placed_nodes);
        this->m_disabled_instances = std::move(compiled_assembly.m_disabled_instances);
        this->m_placed_loads = std::move(compiled_assembly.m_placed_loads);
        this->m_boundaries = std::move(compiled_assembly.m_boundaries);
        this->m_placed_reference_points = std::move(compiled_assembly.m_placed_reference_points);
        this->m_placed_constraints = std::move(compiled_assembly.m_placed_constraints);
        this->m_work_conditions = std::move(compiled_assembly.m_work_conditions);
        this->m_material_overrides = std::move(compiled_assembly.m_material_overrides);
        this->m_part_nodes = std::move(compiled_assembly.m_part_nodes);
        this->m_placed_instances = std::move(compiled_assembly.m_placed_instances);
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
        for (const auto &[name, object] : this->m_instances->entries())
        {
            const auto part_name = object->get_field(&InstanceMembers::m_part_name).value();
            if (!p_assembly.m_part_nodes.contains(part_name))
            {
                const auto nodes = this->m_parts->get(part_name)->get_field(&PartMembers::m_nodes).value();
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
        for (const auto &[name, instance] : this->m_instances->entries())
        {
            const auto part = this->m_parts->get(instance->get_field(&InstanceMembers::m_part_name).value());
            for (const auto &[key, block] :
                 part->get_field(&PartMembers::m_elems).value()->entries())
                Assembly::apply_block_materials(p_snapshot, p_snapshot.m_placed_mesh->table_name(name, key), *block);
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
        const auto point = this->m_reference_points->get(p_name);
        const auto rgc_index = point->get_object_field(ObjectMembers::m_RGC_index).value();
        return static_cast<int>(rgc_index - this->m_instances->size());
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
            const auto target = this->resolve(p_definition.get_field(&PenaltyDoFMembers::m_object_type).value(), name);
            TORCH_CHECK_VALUE(target == "instance" || target == "rp", "Penalty target has no coordinate block");
            const auto local_dof = p_definition.get_field(&PenaltyDoFMembers::m_local_dof).value();
            if (target == "rp")
                p_snapshot.add_load(p_name, std::make_shared<Penalty_DoF>(this->reference_index(name), local_dof, parameters));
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
            const auto reference = this->reference_index(p_definition.get_field(&SelectionMembers::m_rp_name).value());
            if (*kind == LoadKind::concentrated_force)
                p_snapshot.add_load(p_name, std::make_shared<Concentrate_Force>(reference, parameters));
            else if (*kind == LoadKind::moment)
                p_snapshot.add_load(p_name, std::make_shared<Moment>(reference, parameters));
            else if (*kind == LoadKind::spring_rp_point)
                p_snapshot.add_load(p_name, std::make_shared<Spring_RP_Point>(reference, parameters));
            else
            {
                const auto second = this->reference_index(p_definition.get_field(&SelectionMembers::m_second_rp_name).value());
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
        this->m_device_reference.reset();
        const auto &mesh = this->placed_mesh();
        const auto device_nodes = this->placed_nodes().to(this->m_device);
        this->m_device_reference = device_nodes;
        this->m_instances_enabled.clear();
        this->m_loads_enabled.clear();
        this->m_loads_enabled.reserve(this->m_placed_loads.size());

        const auto &instances = mesh.m_instance_order;
        const bool unqualified_instance = instances.empty() && !mesh.m_name.empty();
        std::map<std::string, std::shared_ptr<const Part>> parts;
        const auto initialize_instance = [&](const std::string &p_name, int64_t p_RGC_index) {
            const bool enabled = !this->m_disabled_instances.contains(p_name);
            this->m_work_conditions.m_ins_enabled.insert_or_assign(p_name, enabled);
            if (!enabled)
                return;
            const auto first_node = this->index_start(p_RGC_index) / 3;
            const auto node_count = this->m_RGC_size.at(p_RGC_index).front();
            const auto instance_reference = this->m_device_reference.narrow(0, first_node, node_count);
            const auto placement = this->m_placed_instances.find(p_name);
            if (placement != this->m_placed_instances.end())
            {
                auto instance = placement->second;
                auto [entry, added] = parts.try_emplace(instance.m_part_name);
                if (added)
                    entry->second = this->_initialize_part(
                        p_name, first_node, this->m_part_nodes.at(instance.m_part_name).to(instance_reference), p_with_tangent);
                instance.initialize(entry->second, p_RGC_index, first_node);
                this->m_instances_enabled.push_back(std::move(instance));
            }
            else
            {
                auto part = this->_initialize_part(p_name, first_node, instance_reference, p_with_tangent);
                this->m_instances_enabled.emplace_back(p_name).initialize(std::move(part), p_RGC_index, first_node);
            }
        };
        if (unqualified_instance)
            initialize_instance(mesh.m_name, 0);
        else
        {
            this->m_instances_enabled.reserve(instances.size());
            for (size_t index = 0; index < instances.size(); ++index)
                initialize_instance(instances[index], static_cast<int64_t>(index));
        }

        for (const auto &[name, boundary] : this->m_boundaries)
            this->m_work_conditions.m_boundary_enabled.emplace(name, true);
        for (const auto &constraint : this->m_placed_constraints)
            this->m_work_conditions.m_constraint_enabled.emplace(constraint.m_name, true);
        auto &named_loads = this->m_work_conditions.m_load_info;
        std::map<std::string, size_t> load_positions;
        for (size_t index = 0; index < named_loads.size(); ++index)
            load_positions.emplace(named_loads[index].first, index);
        for (const auto &[name, prescribed] : this->m_placed_loads)
        {
            auto load = prescribed->clone();
            load->initialize(*this);
            load->set_parameters(load->parameters().to(this->m_device));
            this->m_work_conditions.m_load_enabled.emplace(name, true);
            auto value = load->parameters().detach().cpu().clone();
            const auto [position, added] = load_positions.try_emplace(name, named_loads.size());
            if (added)
                named_loads.emplace_back(name, std::move(value));
            else
                named_loads[position->second].second = std::move(value);
            this->m_loads_enabled.push_back(std::move(load));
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
        const auto &mesh = *this->m_placed_mesh;
        const auto &materials = this->m_material_overrides;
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
        for (const auto &[name, instance] : this->m_instances->entries())
        {
            const auto part = this->m_parts->get(instance->get_field(&InstanceMembers::m_part_name).value());
            fields.push_back(Assembly::instance_coordinates(*instance, *part));
        }
        return fields.empty() ? at::empty({0, 3}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }

    at::Tensor Assembly::parameters() const
    {
        std::vector<at::Tensor> fields;
        for (const auto &[name, obj] : this->m_loads->entries())
            if (Assembly::is_enabled(*obj))
                fields.push_back(obj->get_field(&LoadMembers::m_parameter_storage).value().reshape({-1}));
        return fields.empty() ? at::empty({0}, at::TensorOptions().device(at::kCPU).dtype(at::kDouble))
                              : at::cat(fields);
    }

    std::vector<Tensor> Assembly::_RGC_fields(const Tensor &p_RGC_flat) const
    {
        TORCH_CHECK_VALUE(p_RGC_flat.dim() == 1 && p_RGC_flat.numel() == this->m_RGC_list_indexStart.back(),
                          "Invalid redundant coordinate vector");
        std::vector<Tensor> RGC;
        RGC.reserve(this->m_RGC_size.size());
        for (size_t index = 0; index < this->m_RGC_size.size(); ++index)
        {
            const auto start = this->m_RGC_list_indexStart[index];
            const auto count = this->m_RGC_list_indexStart[index + 1] - start;
            RGC.push_back(p_RGC_flat.narrow(0, start, count).view(this->m_RGC_size[index]));
        }
        return RGC;
    }

    std::tuple<Tensor, Tensor, Tensor> Assembly::_assemble_generalized_Matrix(at::TensorList p_RGC,
                                                                            bool p_if_onlyforce) const
    {
        std::vector<Tensor> R_indices, R_values, K_indices, K_values;
        const auto add_response = [&](const std::vector<Tensor> &p_entries, double p_sign) {
            if (p_entries.empty())
                return;
            R_indices.push_back(p_entries[0].to(this->m_device, at::kLong));
            R_values.push_back(p_sign * p_entries[1]);
            if (!p_if_onlyforce)
            {
                K_indices.push_back(p_entries[2].to(this->m_device, at::kLong));
                K_values.push_back(p_sign * p_entries[3]);
            }
        };
        for (const auto &ins : this->m_instances_enabled)
            add_response(ins.structural_stiffness(p_RGC, p_if_onlyforce), 1.);
        for (const auto &f : this->m_loads_enabled)
            add_response(f->get_stiffness(p_RGC, p_if_onlyforce), -1.);
        auto R0 = this->m_device_reference.new_zeros({this->m_RGC_list_indexStart.back()});
        if (!R_values.empty())
            R0.scatter_add_(0, at::cat(R_indices), at::cat(R_values));
        if (p_if_onlyforce)
            return {R0, {}, {}};
        return {R0, K_indices.empty() ? at::empty({2, 0}, R0.options().dtype(at::kLong)) : at::cat(K_indices, 1),
                K_values.empty() ? R0.new_empty({0}) : at::cat(K_values)};
    }

    std::tuple<Tensor, Tensor, Tensor> Assembly::_assemble_reduced_Matrix(
        at::TensorList p_RGC, Tensor p_R, Tensor p_K_indices, Tensor p_K_values) const
    {
        const bool if_onlyforce = !p_K_values.defined();
        for (auto constraint = this->m_placed_constraints.rbegin(); constraint != this->m_placed_constraints.rend(); ++constraint)
        {
            const auto [force, indices, values] =
                constraint->modify_R_K(p_RGC, p_R, if_onlyforce ? std::nullopt : std::optional{p_K_indices},
                                       if_onlyforce ? std::nullopt : std::optional{p_K_values}, if_onlyforce);
            p_R = p_R + force;
            if (!if_onlyforce)
            {
                p_K_indices = at::cat({p_K_indices, indices}, 1);
                p_K_values = at::cat({p_K_values, values});
            }
        }
        const auto mask = this->m_RGC_remain_index_flatten.to(p_R.device());
        const auto R = p_R.index({mask});
        if (if_onlyforce)
            return {R, {}, {}};
        const auto index_remain = mask.index({p_K_indices[0]}) & mask.index({p_K_indices[1]});
        p_K_values = p_K_values.index({index_remain});
        p_K_indices = p_K_indices.index({at::indexing::Slice(), index_remain});
        p_K_indices[0] = std::get<1>(at::_unique2(p_K_indices[0], true, true, false));
        p_K_indices[1] = std::get<1>(at::_unique2(p_K_indices[1], true, true, false));
        return {R, p_K_indices, p_K_values};
    }

    Tensor Assembly::_total_Potential_Energy(at::TensorList p_RGC) const
    {
        auto energy = this->m_device_reference.new_zeros({});
        for (const auto &ins : this->m_instances_enabled)
            energy = energy + ins.potential_energy(p_RGC);
        for (const auto &load : this->m_loads_enabled)
        {
            const auto work = load->get_potential_energy(p_RGC);
            if (work.defined())
                energy = energy - work;
        }
        return energy;
    }

} // namespace torchfea
