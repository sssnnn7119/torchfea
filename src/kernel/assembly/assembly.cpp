#include "assembly/assembly.h"

#include "serialization/archive.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace torchfea
{
    std::string AssemblyDefinition::model_hash(const std::string_view p_data)
    {
        uint64_t hash = 14695981039346656037ULL;
        for (const unsigned char byte : p_data)
        {
            hash = (hash ^ byte) * 1099511628211ULL;
        }
        std::string text(16, '0');
        for (auto digit = text.rbegin(); digit != text.rend(); ++digit)
        {
            *digit = "0123456789abcdef"[hash & 15];
            hash >>= 4;
        }
        return text;
    }

    std::string AssemblyDefinition::get_model_hash() const
    {
        archive::Writer definition;
        this->serialize(definition);
        return model_hash(definition.m_data);
    }

    namespace
    {
        /// Writes definitions in canonical order, optionally substituting the inputs of a solved model.
        /// @param[in,out] p_out Destination archive member.
        /// @param[in] p_definition Persistent assembly topology.
        /// @param[in] p_model Optional working assembly supplying current parameters.
        void write_assembly(archive::Writer &p_out, const AssemblyDefinition &p_definition, const Assembly *p_model)
        {
            if (p_model)
            {
                p_out.named(p_definition.get_parts(), [&](const auto &name, const auto &part)
                            { part.write_inputs(p_out, p_model->get_part(name)); });
                p_out.named(p_definition.get_instances(),
                            [&](const auto &name, const auto &instance)
                            {
                                InstanceDefinition(instance.m_part_name, p_model->get_instance(name).get_parameters())
                                    .serialize(p_out);
                            });
                p_out.named(
                    p_definition.get_reference_points(),
                    [&](const auto &name, const auto &)
                    {
                        ReferencePointDefinition(p_model->get_reference_point(name).get_parameters()).serialize(p_out);
                    });
            }
            else
            {
                p_out.named(p_definition.get_parts());
                p_out.named(p_definition.get_instances());
                p_out.named(p_definition.get_reference_points());
            }
            p_out.named(p_definition.get_loads());
            p_out.named(p_definition.get_constraints());
            p_out.named(p_definition.get_boundaries());
        }
    }

    std::string Assembly::get_model_hash() const
    {
        archive::Writer inputs;
        write_assembly(inputs, this->get_definition(), this);
        return AssemblyDefinition::model_hash(inputs.m_data);
    }

    void AssemblyDefinition::set_part_parameters(const std::string &p_name, PartParameters p_parameters)
    {
        auto &part = this->m_parts_def.at(p_name);
        auto edited = std::make_shared<PartDefinition>(*part);
        edited->m_parameters = std::move(p_parameters);
        part = std::move(edited);
    }

    void AssemblyDefinition::serialize(archive::Writer &p_out) const
    {
        write_assembly(p_out, *this, nullptr);
    }

    std::shared_ptr<AssemblyDefinition> AssemblyDefinition::deserialize(archive::Reader &p_in)
    {
        auto definition = std::make_shared<AssemblyDefinition>();
        if (!p_in.named(definition->m_parts_def) || !p_in.named(definition->m_instances_def) ||
            !p_in.named(definition->m_reference_points_def) || !p_in.named(definition->m_loads_def) ||
            !p_in.named(definition->m_constraints_def) || !p_in.named(definition->m_boundaries_def))
        {
            return {};
        }
        return definition;
    }

    std::shared_ptr<Assembly> AssemblyDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<AssemblyDefinition>(*this);
        }
        auto assembly = std::shared_ptr<Assembly>(new Assembly(std::move(definition)));
        assembly->_bind_children();
        return assembly;
    }

    void Assembly::apply(const WorkCondition *p_start, const WorkCondition &p_target, const double p_alpha)
    {
        TORCH_CHECK(p_alpha >= 0 && p_alpha <= 1, "Load increment must lie in [0,1].");
        TORCH_CHECK(p_target.m_load_parameters.size() == this->m_loads.size(), "Provide parameters for every load.");
        WorkCondition current{p_target.m_name, {}};
        for (const auto &[name, load] : this->m_loads)
        {
            const auto &target = p_target.m_load_parameters.at(name);
            TORCH_CHECK(target, "Missing target parameters for ", name);
            const auto start = p_start ? p_start->m_load_parameters.at(name) : nullptr;
            TORCH_CHECK(!p_start || start, "Missing parent parameters for ", name);
            auto parameters = load->interpolate_parameters(start.get(), *target, p_alpha);
            TORCH_CHECK(parameters && parameters->m_values.defined(), "Missing parameters for ", name);
            parameters->m_values = parameters->m_values.to(this->m_device);
            current.m_load_parameters.emplace(name, std::move(parameters));
        }

        // Bind the worker only after all loads have interpolated successfully.
        this->m_work_condition = std::move(current);
        for (const auto &[name, load] : this->m_loads)
        {
            load->m_parameters = this->m_work_condition.m_load_parameters.at(name);
        }
    }

    std::vector<torch::Tensor> Assembly::enable_load_gradients(const std::vector<std::string> &p_names)
    {
        std::vector<torch::Tensor> leaves;
        leaves.reserve(p_names.size());
        for (const auto &name : p_names)
        {
            auto &record = this->m_work_condition.m_load_parameters.at(name);
            record = record->detached_copy();
            this->get_load(name).m_parameters = record;
            auto leaf = record->m_values;
            leaf.requires_grad_(true);
            leaves.push_back(std::move(leaf));
        }
        return leaves;
    }

    torch::Tensor Assembly::gc_to_rgc(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->_update_rgc(p_gc);
        return rgc.is_same(this->m_rgc) ? rgc.clone() : rgc;
    }

    System Assembly::_assemble_gc(const torch::Tensor &p_gc, const bool p_tangent) const
    {
        const auto rgc = this->_update_rgc(p_gc);
        auto system = this->_assemble(rgc, p_tangent);
        const auto &constraints = this->m_ordered_constraints;
        if (!constraints.empty() && !this->m_boundaries.empty())
        {
            system.m_force = system.m_force.masked_fill(this->m_fixed, 0.);
            if (p_tangent)
            {
                const auto keep = ~this->m_fixed.index({system.m_indices}).any(0);
                system.m_indices = system.m_indices.index({torch::indexing::Slice(), keep});
                system.m_values = system.m_values.index({keep});
            }
        }
        for (auto it = constraints.rbegin(); it != constraints.rend(); ++it)
        {
            (*it)->modify_R_K(rgc, system.m_force, system.m_indices, system.m_values);
        }
        system.m_force = system.m_force.index_select(0, this->m_free);
        if (p_tangent)
        {
            const auto indices = this->m_inverse.index({system.m_indices});
            const auto keep = (indices[0] >= 0) & (indices[1] >= 0);
            system.m_indices = indices.index({torch::indexing::Slice(), keep});
            system.m_values = system.m_values.index({keep});
        }
        return system;
    }

    torch::Tensor Assembly::total_potential_energy(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->_update_rgc(p_gc);
        auto energy = p_gc.new_zeros({});
        for (const auto &[name, instance] : this->m_instances)
        {
            energy = energy + instance->get_potential_energy(rgc);
        }
        for (const auto &[name, load] : this->m_loads)
        {
            energy = energy - load->get_potential_energy(rgc);
        }
        return energy;
    }

    torch::Tensor Assembly::_update_rgc(const torch::Tensor &p_gc) const
    {
        // Direct model queries use the initialized numbering without preparing element geometry.
        const bool prepared = this->is_prepared();
        const auto free = prepared ? this->m_free : torch::tensor(this->m_layout->m_free, torch::kLong);
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == free.numel() && p_gc.scalar_type() == torch::kDouble &&
                        p_gc.device() == free.device(),
                    "Invalid reduced coordinates.");
        const bool tracking = prepared && at::GradMode::is_enabled();
        auto rgc =
            prepared ? this->m_rgc : torch::empty({static_cast<int64_t>(this->get_num_rgc_dofs())}, p_gc.options());
        if (tracking)
        {
            rgc = rgc.detach();
        }
        rgc.zero_().index_copy_(0, free, p_gc);
        for (const auto &constraint : this->m_ordered_constraints)
        {
            constraint->modify_RGC(rgc);
        }
        if (!this->m_boundaries.empty())
        {
            const auto fixed = prepared ? this->m_fixed : torch::tensor(this->m_layout->m_fixed, torch::kBool);
            rgc.masked_fill_(fixed, 0.);
        }
        // Downstream operations may save the displacement values until backward.
        return tracking ? rgc.clone() : rgc;
    }

    System Assembly::_assemble(const torch::Tensor &p_rgc, const bool p_tangent) const
    {
        std::vector<torch::Tensor> indices;
        std::vector<torch::Tensor> forces;
        std::vector<torch::Tensor> rows;
        std::vector<torch::Tensor> values;

        /// Collects a component's force and optional tangent with the residual sign.
        ///
        /// @param[in] p_provider Component evaluated at the current full displacements.
        /// @param[in] p_external True to subtract external force and tangent contributions.
        const auto append = [&](const EnergyProvider &p_provider, const bool p_external)
        {
            ForceContribution force;
            if (p_tangent)
            {
                auto response = p_provider.get_force_and_tangent(p_rgc);
                force = std::move(response.m_force);
                rows.push_back(response.m_indices);
                values.push_back(p_external ? -response.m_values : response.m_values);
            }
            else
            {
                force = p_provider.get_force(p_rgc);
            }
            indices.push_back(force.m_indices);
            forces.push_back(p_external ? -force.m_values : force.m_values);
        };
        for (const auto &[name, instance] : this->m_instances)
        {
            append(*instance, false);
        }
        for (const auto &[name, load] : this->m_loads)
        {
            append(*load, true);
        }
        auto residual = torch::zeros_like(p_rgc);
        if (!indices.empty())
        {
            residual.index_add_(0, torch::cat(indices), torch::cat(forces));
        }
        if (!p_tangent)
        {
            return {residual, {}, {}};
        }
        return {residual, rows.empty() ? torch::empty({2, 0}, this->m_free.options()) : torch::cat(rows, 1),
                values.empty() ? p_rgc.slice(0, 0, 0) : torch::cat(values)};
    }

    void Assembly::initialize()
    {
        int64_t offset = 0;
        /// @param[in,out] p_components Models receiving consecutive full-coordinate ranges.
        const auto assign_ranges = [&offset](const auto &p_components)
        {
            for (const auto &[name, component] : p_components)
            {
                AssemblyMember &model = *component;
                const auto count = model._get_required_rgc_dofs();
                TORCH_CHECK(count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - offset),
                            "RGC range exceeds the LibTorch index limit for ", name);
                const auto end = offset + static_cast<int64_t>(count);
                model.m_rgc_slice = {offset, end};
                offset = end;
            }
        };
        assign_ranges(this->m_instances);
        assign_ranges(this->m_reference_points);
        assign_ranges(this->m_loads);
        assign_ranges(this->m_constraints);
        assign_ranges(this->m_boundaries);
        auto &layout = *this->m_layout;
        layout.m_inverse.assign(offset, -1);
        layout.m_fixed.assign(this->m_boundaries.empty() ? 0 : offset, 0);

        std::vector<uint8_t> mask(offset);
        for (const auto &[name, instance] : this->m_instances)
        {
            instance->set_required_DoFs(mask);
        }
        for (const auto &[name, load] : this->m_loads)
        {
            load->set_required_DoFs(mask);
        }

        // Sort by dependency before removing the dependent coordinates in reverse order.
        std::vector<std::string> pending;
        std::vector<uint8_t> written(this->m_constraints.empty() ? 0 : offset);
        for (const auto &[name, constraint] : this->m_constraints)
        {
            constraint->build_dofs();
            for (const auto index : constraint->get_output_dofs())
            {
                TORCH_CHECK(!written.at(index), "Repeated dependent coordinate: ", name);
                written[index] = 1;
            }
            pending.push_back(name);
        }
        auto &order = layout.m_constraint_order;
        order.clear();
        this->m_ordered_constraints.clear();
        while (!pending.empty())
        {
            const auto ready = std::find_if(pending.begin(), pending.end(),
                                            [&](const std::string &p_name)
                                            {
                                                const auto &inputs = this->get_constraint(p_name).get_input_dofs();
                                                return std::none_of(inputs.begin(), inputs.end(), [&](int64_t p_index)
                                                                    { return written.at(p_index); });
                                            });
            TORCH_CHECK(ready != pending.end(), "Cyclic constraint dependencies.");
            const auto &constraint = this->m_constraints.at(*ready);
            for (const auto index : constraint->get_output_dofs())
            {
                written[index] = 0;
            }
            this->m_ordered_constraints.push_back(constraint);
            order.push_back(std::move(*ready));
            pending.erase(ready);
        }
        for (auto it = this->m_ordered_constraints.rbegin(); it != this->m_ordered_constraints.rend(); ++it)
        {
            (*it)->set_required_DoFs(mask);
        }

        for (const auto &[name, boundary] : this->m_boundaries)
        {
            boundary->build_dofs();
            boundary->set_required_DoFs(mask);
            for (const auto index : boundary->get_output_dofs())
            {
                layout.m_fixed[index] = 1;
            }
        }
        layout.m_free.clear();
        for (int64_t index = 0; index < offset; ++index)
        {
            if (mask[index])
            {
                layout.m_inverse[index] = static_cast<int64_t>(layout.m_free.size());
                layout.m_free.push_back(index);
            }
        }
    }

    void Assembly::prepare()
    {
        TORCH_CHECK(this->m_device.is_cpu(), "Prepare the CPU assembly before copying it to a device.");
        this->m_rgc.reset();
        // Another worker can retain the previous condition even after this model releases it.
        if (!this->m_work_condition.m_load_parameters.empty())
        {
            this->m_work_condition = {};
            for (const auto &[name, load] : this->m_loads)
            {
                load->m_parameters.reset();
            }
        }
        this->m_free = torch::tensor(this->m_layout->m_free, torch::kLong);
        this->m_fixed = torch::tensor(this->m_layout->m_fixed, torch::kBool);
        this->m_inverse = torch::tensor(this->m_layout->m_inverse, torch::kLong);
        for (const auto &[name, part] : this->m_parts)
        {
            part->prepare();
        }
        for (const auto &[name, instance] : this->m_instances)
        {
            instance->prepare();
        }
        for (const auto &[name, point] : this->m_reference_points)
        {
            point->prepare();
        }
        for (const auto &[name, load] : this->m_loads)
        {
            load->prepare();
        }
        for (const auto &[name, constraint] : this->m_constraints)
        {
            constraint->prepare();
        }
        for (const auto &[name, boundary] : this->m_boundaries)
        {
            boundary->prepare();
        }
        // A workspace is available only after every child has completed preparation.
        this->m_rgc = torch::zeros({this->m_inverse.numel()}, torch::kDouble);
    }

    void Assembly::set_parameters(const ComponentParameters &p_parameters)
    {
        TORCH_CHECK(dynamic_cast<const Parameters *>(&p_parameters), "Expected AssemblyParameters.");
    }

    Assembly::Assembly(std::shared_ptr<const AssemblyDefinition> p_definition)
        : m_definition(std::move(p_definition)), m_layout(std::make_shared<CoordinateLayout>())
    {
        for (const auto &[name, part_def] : this->m_definition->get_parts())
        {
            this->m_parts.emplace(name, part_def->create_component());
        }
        for (const auto &[name, instance_def] : this->m_definition->get_instances())
        {
            this->m_instances.emplace(name, instance_def->create_component());
        }
        for (const auto &[name, reference_point_def] : this->m_definition->get_reference_points())
        {
            TORCH_CHECK(!this->m_instances.contains(name), "Duplicate coordinate owner: ", name);
            this->m_reference_points.emplace(name, reference_point_def->create_component());
        }
        for (const auto &[name, load_def] : this->m_definition->get_loads())
        {
            TORCH_CHECK(load_def, "Missing load definition: ", name);
            auto load = load_def->create_component();
            TORCH_CHECK(load, "Missing load model: ", name);
            this->m_loads.emplace(name, std::move(load));
        }
        for (const auto &[name, constraint_def] : this->m_definition->get_constraints())
        {
            TORCH_CHECK(constraint_def, "Missing constraint definition: ", name);
            auto constraint = constraint_def->create_component();
            TORCH_CHECK(constraint, "Missing constraint model: ", name);
            this->m_constraints.emplace(name, std::move(constraint));
        }
        for (const auto &[name, boundary_def] : this->m_definition->get_boundaries())
        {
            TORCH_CHECK(boundary_def, "Missing boundary definition: ", name);
            auto boundary = boundary_def->create_component();
            TORCH_CHECK(boundary, "Missing boundary model: ", name);
            this->m_boundaries.emplace(name, std::move(boundary));
        }
    }

    std::pair<int64_t, int64_t> Assembly::get_rgc_slice(const std::string &p_name) const
    {
        const auto instance = this->m_instances.find(p_name);
        return instance == this->m_instances.end() ? this->get_reference_point(p_name).get_rgc_slice()
                                                   : instance->second->get_rgc_slice();
    }

    torch::Tensor Assembly::get_initial_gc() const
    {
        return torch::zeros({static_cast<int64_t>(this->get_num_gc_dofs())},
                            torch::TensorOptions().dtype(torch::kDouble).device(this->m_device));
    }

    std::shared_ptr<Assembly> Assembly::shallow_copy(const torch::Device p_device, const bool p_share_components) const
    {
        const auto device = resolve_device(p_device);
        const bool prepared = this->is_prepared();
        if (!device.is_cpu() && !prepared)
        {
            const auto cpu = this->shallow_copy(torch::kCPU);
            cpu->prepare();
            return cpu->shallow_copy(device);
        }
        auto copy = std::shared_ptr<Assembly>(new Assembly());
        copy->m_definition = this->m_definition;
        copy->m_device = device;
        copy->m_layout = this->m_layout;
        if (prepared)
        {
            copy->m_free = this->m_free.to(device);
            copy->m_fixed = this->m_fixed.to(device);
            copy->m_inverse = this->m_inverse.to(device);
            copy->m_rgc = torch::zeros_like(this->m_rgc, this->m_rgc.options().device(device));
        }
        /// Shallow-copies one family of named components to the target device.
        /// @param[in] p_source Named models of one family.
        /// @param[out] p_target Matching models in the destination assembly.
        const auto shallow_copy_models = [device](const auto &p_source, auto &p_target)
        {
            for (const auto &[name, model] : p_source)
            {
                p_target.emplace(name, model->shallow_copy(device));
            }
        };
        // Each worker owns its loads even when the rest of the model is shared.
        shallow_copy_models(this->m_loads, copy->m_loads);
        if (p_share_components && prepared && device == this->m_device)
        {
            copy->m_parts = this->m_parts;
            copy->m_instances = this->m_instances;
            copy->m_reference_points = this->m_reference_points;
            copy->m_constraints = this->m_constraints;
            copy->m_ordered_constraints = this->m_ordered_constraints;
            copy->m_boundaries = this->m_boundaries;
            for (const auto &[name, load] : copy->m_loads)
            {
                load->bind_parent(copy);
            }
        }
        else
        {
            shallow_copy_models(this->m_parts, copy->m_parts);
            shallow_copy_models(this->m_instances, copy->m_instances);
            shallow_copy_models(this->m_reference_points, copy->m_reference_points);
            shallow_copy_models(this->m_constraints, copy->m_constraints);
            shallow_copy_models(this->m_boundaries, copy->m_boundaries);
            copy->_bind_children();
            for (const auto &name : this->m_layout->m_constraint_order)
            {
                copy->m_ordered_constraints.push_back(copy->m_constraints.at(name));
            }
        }

        // Rebind an active condition only after all placement and surface references are valid.
        if (!this->m_work_condition.m_load_parameters.empty())
        {
            if (device == this->m_device)
            {
                copy->m_work_condition = this->m_work_condition;
                for (const auto &[name, load] : copy->m_loads)
                {
                    load->m_parameters = copy->m_work_condition.m_load_parameters.at(name);
                }
            }
            else
            {
                copy->apply(nullptr, this->m_work_condition, 1.);
            }
        }
        return copy;
    }

    void Assembly::_bind_children()
    {
        const std::weak_ptr<const Assembly> owner = this->weak_from_this();
        for (const auto &[name, part] : this->m_parts)
        {
            part->bind_parent(owner);
        }
        for (const auto &[name, instance] : this->m_instances)
        {
            const auto &part_name = instance->get_definition().m_part_name;
            const auto part = this->m_parts.find(part_name);
            if (part == this->m_parts.end())
            {
                throw std::out_of_range("Unknown part for instance " + name + ": " + part_name);
            }
            instance->bind_parent(owner);
            instance->m_layout = this->m_layout;
            instance->m_part = part->second;
        }
        for (const auto &[name, reference_point] : this->m_reference_points)
        {
            reference_point->bind_parent(owner);
        }
        for (const auto &[name, load] : this->m_loads)
        {
            load->bind_parent(owner);
        }
        for (const auto &[name, constraint] : this->m_constraints)
        {
            constraint->bind_parent(owner);
        }
        for (const auto &[name, boundary] : this->m_boundaries)
        {
            boundary->bind_parent(owner);
        }
    }
} // namespace torchfea
