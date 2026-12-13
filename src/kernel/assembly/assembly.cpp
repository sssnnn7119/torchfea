#include "assembly/assembly.h"

#include "serialization/definition.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace torchfea
{

    void AssemblyDefinition::serialize(archive::Writer &p_out) const
    {
        const auto &types = archive::registry();
        p_out.named(this->m_parts_def, [&](const auto &p_part) { p_part->serialize(p_out); });
        p_out.named(this->m_instances_def, [&](const auto &p_instance) { p_instance->serialize(p_out); });
        p_out.named(this->m_reference_points_def, [&](const auto &p_point) { p_point->serialize(p_out); });
        p_out.named(this->m_loads_def, [&](const auto &p_load) { types.m_loads.write(p_out, *p_load); });
        p_out.named(this->m_constraints_def, [&](const auto &p_constraint)
        {
            types.m_constraints.write(p_out, *p_constraint);
        });
        p_out.named(this->m_boundaries_def, [&](const auto &p_boundary) { types.m_boundaries.write(p_out, *p_boundary); });
    }

    AssemblyDefinition AssemblyDefinition::deserialize(archive::Reader &p_in)
    {
        const auto &types = archive::registry();
        AssemblyDefinition definition;
        p_in.named(definition.m_parts_def, [&] { return PartDefinition::deserialize(p_in); });
        p_in.named(definition.m_instances_def, [&] { return InstanceDefinition::deserialize(p_in); });
        p_in.named(definition.m_reference_points_def, [&] { return ReferencePointDefinition::deserialize(p_in); });
        p_in.named(definition.m_loads_def, [&] { return types.m_loads.read(p_in); });
        p_in.named(definition.m_constraints_def, [&] { return types.m_constraints.read(p_in); });
        p_in.named(definition.m_boundaries_def, [&] { return types.m_boundaries.read(p_in); });
        return definition;
    }

    std::shared_ptr<Assembly> AssemblyDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<AssemblyDefinition>(*this);
        }
        return std::shared_ptr<Assembly>(new Assembly(std::move(definition)));
    }

    AssemblyRuntime::AssemblyRuntime(const torch::Device p_device)
    {
        this->m_device = p_device;
    }

    AssemblyRuntime::AssemblyRuntime(const AssemblyRuntime &p_source)
        : Runtime(p_source), m_revision(p_source.m_revision),
          m_state(p_source.m_state), m_rgc(torch::zeros_like(p_source.m_rgc))
    {
        for (const auto &[name, load] : p_source.m_loads_runtime)
        {
            auto worker = load->create_worker_runtime();
            TORCH_CHECK(worker && worker->get_device() == this->m_device, "Invalid worker load runtime: ", name);
            this->m_loads_runtime.emplace(name, std::move(worker));
        }
    }

    std::pair<int64_t, int64_t> AssemblyRuntime::get_rgc_slice(const std::string &p_name) const
    {
        const auto instance = this->m_state.m_instances_runtime.find(p_name);
        if (instance != this->m_state.m_instances_runtime.end())
        {
            return instance->second->get_rgc_slice();
        }
        return this->get_reference_point(p_name).get_rgc_slice();
    }

    const PartRuntime &AssemblyRuntime::get_part(const std::string &p_name) const
    {
        return *this->m_state.m_parts_runtime.at(p_name);
    }

    const InstanceRuntime &AssemblyRuntime::get_instance(const std::string &p_name) const
    {
        return *this->m_state.m_instances_runtime.at(p_name);
    }

    const ReferencePointRuntime &AssemblyRuntime::get_reference_point(const std::string &p_name) const
    {
        return *this->m_state.m_reference_points_runtime.at(p_name);
    }

    const BaseLoadRuntime &AssemblyRuntime::get_load(const std::string &p_name) const
    {
        return *this->m_loads_runtime.at(p_name);
    }

    const BaseConstraintRuntime &AssemblyRuntime::get_constraint(const std::string &p_name) const
    {
        return *this->m_state.m_constraints_runtime.at(p_name);
    }

    const BoundaryRuntime &AssemblyRuntime::get_boundary(const std::string &p_name) const
    {
        return *this->m_state.m_boundaries_runtime.at(p_name);
    }

    torch::Tensor AssemblyRuntime::get_initial_gc() const
    {
        return torch::zeros({this->m_state.m_free.numel()},
                            this->m_state.m_free.options().dtype(torch::kDouble));
    }

    void AssemblyRuntime::apply(const WorkCondition *p_start, const WorkCondition &p_target,
                                const double p_alpha)
    {
        TORCH_CHECK(p_alpha >= 0 && p_alpha <= 1, "Load increment must lie in [0,1].");
        TORCH_CHECK(p_target.m_load_parameters.size() == this->m_loads_runtime.size(),
                    "Provide parameters for every load.");
        std::vector<std::pair<BaseLoadRuntime *, std::shared_ptr<const LoadParameters>>> values;
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            const auto &target = p_target.m_load_parameters.at(name);
            TORCH_CHECK(target, "Missing target parameters for ", name);
            const auto start = p_start ? p_start->m_load_parameters.at(name) : nullptr;
            TORCH_CHECK(!p_start || start, "Missing parent parameters for ", name);
            auto current = load->interpolate_parameters(start.get(), *target, p_alpha);
            TORCH_CHECK(current, "Invalid load interpolation: ", name);
            values.emplace_back(load.get(), std::move(current));
        }
        for (const auto &[load, parameters] : values)
        {
            load->set_work_condition(*parameters);
        }
    }

    torch::Tensor AssemblyRuntime::gc_to_rgc(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->_update_rgc(p_gc);
        return rgc.is_same(this->m_rgc) ? rgc.clone() : rgc;
    }

    torch::Tensor AssemblyRuntime::assemble_rgc_force(const torch::Tensor &p_gc) const
    {
        return this->_assemble(this->_update_rgc(p_gc), false).m_force;
    }

    torch::Tensor AssemblyRuntime::assemble_gc_force(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->_update_rgc(p_gc);
        auto force = this->_assemble(rgc, false).m_force;
        if (!this->m_state.m_constraints_runtime.empty())
        {
            force = force.masked_fill(this->m_state.m_fixed, 0.);
            torch::Tensor indices;
            torch::Tensor values;
            for (auto it = this->m_state.m_ordered_constraints_runtime.rbegin();
                 it != this->m_state.m_ordered_constraints_runtime.rend(); ++it)
            {
                it->get().modify_R_K(rgc, force, indices, values);
            }
        }
        return force.index_select(0, this->m_state.m_free);
    }

    System AssemblyRuntime::assemble_rgc_system(const torch::Tensor &p_gc) const
    {
        return this->_assemble(this->_update_rgc(p_gc), true);
    }

    System AssemblyRuntime::assemble_gc_system(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->_update_rgc(p_gc);
        auto full = this->_assemble(rgc, true);
        if (!this->m_state.m_constraints_runtime.empty())
        {
            full.m_force = full.m_force.masked_fill(this->m_state.m_fixed, 0.);
            const auto keep = ~this->m_state.m_fixed.index({full.m_indices}).any(0);
            full.m_indices = full.m_indices.index({torch::indexing::Slice(), keep});
            full.m_values = full.m_values.index({keep});
            for (auto it = this->m_state.m_ordered_constraints_runtime.rbegin();
                 it != this->m_state.m_ordered_constraints_runtime.rend(); ++it)
            {
                it->get().modify_R_K(rgc, full.m_force, full.m_indices, full.m_values);
            }
        }
        const auto indices = this->m_state.m_inverse.index({full.m_indices});
        const auto keep = (indices[0] >= 0) & (indices[1] >= 0);
        return {full.m_force.index_select(0, this->m_state.m_free),
                indices.index({torch::indexing::Slice(), keep}), full.m_values.index({keep})};
    }

    torch::Tensor AssemblyRuntime::total_potential_energy(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->_update_rgc(p_gc);
        auto energy = p_gc.new_zeros({});
        for (const auto &[name, instance] : this->m_state.m_instances_runtime)
        {
            energy = energy + instance->get_potential_energy(rgc);
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            energy = energy - load->get_potential_energy(rgc);
        }
        return energy;
    }

    torch::Tensor AssemblyRuntime::_update_rgc(const torch::Tensor &p_gc) const
    {
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == this->m_state.m_free.numel() &&
                        p_gc.scalar_type() == torch::kDouble &&
                        p_gc.device() == this->m_state.m_free.device(),
                    "Invalid reduced coordinates.");
        // Reuse the same storage without attaching a trial's graph to the worker.
        const bool tracking = at::GradMode::is_enabled();
        auto rgc = tracking ? this->m_rgc.detach() : this->m_rgc;
        rgc.zero_().index_copy_(0, this->m_state.m_free, p_gc);
        for (const auto &constraint : this->m_state.m_ordered_constraints_runtime)
        {
            constraint.get().modify_RGC(rgc);
        }
        if (!this->m_state.m_boundaries_runtime.empty())
        {
            rgc.masked_fill_(this->m_state.m_fixed, 0.);
        }
        // Downstream operations may save the displacement values until backward.
        return tracking ? rgc.clone() : rgc;
    }

    System AssemblyRuntime::_assemble(const torch::Tensor &p_rgc, const bool p_tangent) const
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
        for (const auto &[name, instance] : this->m_state.m_instances_runtime)
        {
            append(*instance, false);
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            append(*load, true);
        }
        auto residual = torch::zeros_like(p_rgc);
        if (!indices.empty())
        {
            residual = residual.index_add(0, torch::cat(indices), torch::cat(forces));
        }
        return {residual,
                rows.empty() ? torch::empty({2, 0}, this->m_state.m_free.options()) : torch::cat(rows, 1),
                values.empty() ? p_rgc.slice(0, 0, 0) : torch::cat(values)};
    }

    void AssemblyRuntime::_build_dofs(const AssemblyRuntime *p_previous)
    {
        auto &state = this->m_state;
        int64_t offset = 0;
        // Assign one contiguous range and verify the same component has the same offsets on every device.
        const auto assign_range = [&offset](const std::string &p_name, ComponentRuntime &p_runtime,
                                            const ComponentRuntime *p_previous_runtime)
        {
            const auto count = p_runtime.get_num_rgc_dofs();
            TORCH_CHECK(count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - offset),
                        "RGC range exceeds the LibTorch index limit for ", p_name);
            const auto end = offset + static_cast<int64_t>(count);
            p_runtime.m_rgc_slice = {offset, end};
            if (p_previous_runtime)
            {
                TORCH_CHECK(p_previous_runtime->get_rgc_slice() == p_runtime.m_rgc_slice,
                            "Inconsistent RGC ranges across devices for ", p_name);
            }
            offset = end;
        };
        for (const auto &[name, instance] : state.m_instances_runtime)
        {
            assign_range(name, *instance, p_previous ? &p_previous->get_instance(name) : nullptr);
        }
        for (const auto &[name, reference_point] : state.m_reference_points_runtime)
        {
            assign_range(name, *reference_point, p_previous ? &p_previous->get_reference_point(name) : nullptr);
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            assign_range(name, *load, p_previous ? &p_previous->get_load(name) : nullptr);
        }
        for (const auto &[name, constraint] : state.m_constraints_runtime)
        {
            assign_range(name, *constraint, p_previous ? &p_previous->get_constraint(name) : nullptr);
        }
        for (const auto &[name, boundary] : state.m_boundaries_runtime)
        {
            assign_range(name, *boundary, p_previous ? &p_previous->get_boundary(name) : nullptr);
        }

        auto mask = torch::zeros({offset}, torch::kBool);
        for (const auto &[name, instance] : state.m_instances_runtime)
        {
            instance->set_required_DoFs(mask);
        }
        for (const auto &[name, point] : state.m_reference_points_runtime)
        {
            point->set_required_DoFs(mask);
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            load->set_required_DoFs(mask);
        }

        // Sort by dependency before removing the dependent coordinates in reverse order.
        std::vector<std::string> pending;
        auto written = torch::zeros_like(mask);
        for (const auto &[name, constraint] : state.m_constraints_runtime)
        {
            constraint->build_dofs();
            const auto &outputs = constraint->get_output_dofs();
            TORCH_CHECK(!written.index_select(0, outputs).any().item<bool>() &&
                            std::get<0>(torch::_unique(outputs)).numel() == outputs.numel(),
                        "Repeated dependent coordinate: ", name);
            written.index_fill_(0, outputs, true);
            pending.push_back(name);
        }
        while (!pending.empty())
        {
            const auto ready = std::find_if(pending.begin(), pending.end(), [&](const std::string &p_name)
            {
                const auto &inputs = this->get_constraint(p_name).get_input_dofs();
                return !written.index_select(0, inputs).any().item<bool>();
            });
            TORCH_CHECK(ready != pending.end(), "Cyclic constraint dependencies.");
            const auto &constraint = this->get_constraint(*ready);
            written.index_fill_(0, constraint.get_output_dofs(), false);
            state.m_ordered_constraints_runtime.emplace_back(constraint);
            pending.erase(ready);
        }
        for (auto it = state.m_ordered_constraints_runtime.rbegin();
             it != state.m_ordered_constraints_runtime.rend(); ++it)
        {
            it->get().set_required_DoFs(mask);
        }

        auto fixed = torch::zeros_like(mask);
        for (const auto &[name, boundary] : state.m_boundaries_runtime)
        {
            boundary->build_dofs();
            boundary->set_required_DoFs(mask);
            fixed.index_fill_(0, boundary->get_output_dofs(), true);
        }
        state.m_fixed = fixed.to(this->m_device);
        state.m_free = torch::nonzero(mask).flatten().to(this->m_device);
        state.m_inverse = mask.to(torch::kLong).cumsum(0).sub(1).masked_fill(~mask, -1).to(this->m_device);
        this->m_rgc = torch::zeros({offset}, state.m_free.options().dtype(torch::kDouble));
    }

    void AssemblyRuntime::initialize()
    {
        for (const auto &[name, part] : this->m_state.m_parts_runtime)
        {
            part->initialize();
        }
        for (const auto &[name, instance] : this->m_state.m_instances_runtime)
        {
            instance->initialize();
        }
        for (const auto &[name, point] : this->m_state.m_reference_points_runtime)
        {
            point->initialize();
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            load->initialize();
        }
        for (const auto &[name, constraint] : this->m_state.m_constraints_runtime)
        {
            constraint->initialize();
        }
        for (const auto &[name, boundary] : this->m_state.m_boundaries_runtime)
        {
            boundary->initialize();
        }
    }

    void Assembly::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected AssemblyParameters.");
        this->m_parameters = parameters->clone();
    }

    std::shared_ptr<const AssemblyRuntime> Assembly::get_shared_runtime(const torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    Assembly::Assembly(std::shared_ptr<const AssemblyDefinition> p_definition) : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
        for (const auto &[name, part_def] : this->m_definiition->get_parts())
        {
            TORCH_CHECK(part_def, "Missing Part definition: ", name);
            auto part = part_def->create_component();
            TORCH_CHECK(part, "Missing Part model: ", name);
            this->m_parts.emplace(name, std::move(part));
        }
        for (const auto &[name, instance_def] : this->m_definiition->get_instances())
        {
            TORCH_CHECK(instance_def, "Missing Instance definition: ", name);
            if (!this->m_parts.contains(instance_def->m_part_name))
            {
                throw std::out_of_range("Unknown part for instance " + name + ": " + instance_def->m_part_name);
            }
            auto instance = instance_def->create_component();
            TORCH_CHECK(instance, "Missing Instance model: ", name);
            this->m_instances.emplace(name, std::move(instance));
        }
        for (const auto &[name, reference_point_def] : this->m_definiition->get_reference_points())
        {
            TORCH_CHECK(reference_point_def, "Missing ReferencePoint definition: ", name);
            TORCH_CHECK(!this->m_instances.contains(name), "Duplicate coordinate owner: ", name);
            auto reference_point = reference_point_def->create_component();
            TORCH_CHECK(reference_point, "Missing ReferencePoint model: ", name);
            this->m_reference_points.emplace(name, std::move(reference_point));
        }
        for (const auto &[name, load_def] : this->m_definiition->get_loads())
        {
            TORCH_CHECK(load_def, "Missing load definition: ", name);
            auto load = load_def->create_component();
            TORCH_CHECK(load, "Missing load model: ", name);
            this->m_loads.emplace(name, std::move(load));
        }
        for (const auto &[name, constraint_def] : this->m_definiition->get_constraints())
        {
            TORCH_CHECK(constraint_def, "Missing constraint definition: ", name);
            auto constraint = constraint_def->create_component();
            TORCH_CHECK(constraint, "Missing constraint model: ", name);
            this->m_constraints.emplace(name, std::move(constraint));
        }
        for (const auto &[name, boundary_def] : this->m_definiition->get_boundaries())
        {
            TORCH_CHECK(boundary_def, "Missing boundary definition: ", name);
            auto boundary = boundary_def->create_component();
            TORCH_CHECK(boundary, "Missing boundary model: ", name);
            this->m_boundaries.emplace(name, std::move(boundary));
        }
    }

    Assembly::~Assembly() = default;

    Part &Assembly::get_part(const std::string &p_name)
    {
        return *this->m_parts.at(p_name);
    }

    const Part &Assembly::get_part(const std::string &p_name) const
    {
        return *this->m_parts.at(p_name);
    }

    Instance &Assembly::get_instance(const std::string &p_name)
    {
        return *this->m_instances.at(p_name);
    }

    const Instance &Assembly::get_instance(const std::string &p_name) const
    {
        return *this->m_instances.at(p_name);
    }

    ReferencePoint &Assembly::get_reference_point(const std::string &p_name)
    {
        return *this->m_reference_points.at(p_name);
    }

    const ReferencePoint &Assembly::get_reference_point(const std::string &p_name) const
    {
        return *this->m_reference_points.at(p_name);
    }

    BaseLoad &Assembly::get_load(const std::string &p_name)
    {
        return *this->m_loads.at(p_name);
    }

    const BaseLoad &Assembly::get_load(const std::string &p_name) const
    {
        return *this->m_loads.at(p_name);
    }

    BaseConstraint &Assembly::get_constraint(const std::string &p_name)
    {
        return *this->m_constraints.at(p_name);
    }

    const BaseConstraint &Assembly::get_constraint(const std::string &p_name) const
    {
        return *this->m_constraints.at(p_name);
    }

    BaseBoundary &Assembly::get_boundary(const std::string &p_name)
    {
        return *this->m_boundaries.at(p_name);
    }

    const BaseBoundary &Assembly::get_boundary(const std::string &p_name) const
    {
        return *this->m_boundaries.at(p_name);
    }

    AssemblyRuntime &Assembly::get_runtime(const torch::Device p_device)
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    const AssemblyRuntime &Assembly::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    void Assembly::build_runtimes(const std::vector<torch::Device> &p_devices)
    {
        this->clear_runtimes();
        for (const auto requested : p_devices)
        {
            const auto device = resolve_device(requested);
            if (this->m_runtimes.contains(device))
            {
                continue;
            }

            const auto runtime = std::shared_ptr<Runtime>(new Runtime(device));
            auto &state = runtime->m_state;
            for (const auto &[name, part] : this->m_parts)
            {
                auto part_runtime = part->create_runtime(device);
                TORCH_CHECK(part_runtime && part_runtime->get_device() == device,
                            "Invalid Part runtime: ", name);
                state.m_parts_runtime.emplace(name, std::move(part_runtime));
            }
            for (const auto &[name, instance] : this->m_instances)
            {
                const auto &part_runtime = state.m_parts_runtime.at(instance->get_definition().m_part_name);
                auto instance_runtime = instance->create_runtime(part_runtime);
                TORCH_CHECK(instance_runtime && instance_runtime->get_device() == device,
                            "Invalid Instance runtime: ", name);
                instance_runtime->bind_assembly(runtime);
                state.m_instances_runtime.emplace(name, std::move(instance_runtime));
            }
            for (const auto &[name, reference_point] : this->m_reference_points)
            {
                auto reference_point_runtime = reference_point->create_runtime(device);
                TORCH_CHECK(reference_point_runtime && reference_point_runtime->get_device() == device,
                            "Invalid ReferencePoint runtime: ", name);
                reference_point_runtime->bind_assembly(runtime);
                state.m_reference_points_runtime.emplace(name, std::move(reference_point_runtime));
            }
            for (const auto &[name, load] : this->m_loads)
            {
                auto load_runtime = load->create_runtime(device);
                TORCH_CHECK(load_runtime && load_runtime->get_device() == device,
                            "Invalid load runtime: ", name);
                load_runtime->bind_assembly(runtime);
                runtime->m_loads_runtime.emplace(name, std::move(load_runtime));
            }
            for (const auto &[name, constraint] : this->m_constraints)
            {
                auto constraint_runtime = constraint->create_runtime(device);
                TORCH_CHECK(constraint_runtime && constraint_runtime->get_device() == device,
                            "Invalid constraint runtime: ", name);
                constraint_runtime->bind_assembly(runtime);
                state.m_constraints_runtime.emplace(name, std::move(constraint_runtime));
            }
            for (const auto &[name, boundary] : this->m_boundaries)
            {
                auto boundary_runtime = boundary->create_runtime(device);
                TORCH_CHECK(boundary_runtime && boundary_runtime->get_device() == device,
                            "Invalid boundary runtime: ", name);
                boundary_runtime->bind_assembly(runtime);
                state.m_boundaries_runtime.emplace(name, std::move(boundary_runtime));
            }

            runtime->_build_dofs(this->m_runtimes.empty() ? nullptr : this->m_runtimes.begin()->second.get());
            runtime->initialize();
            runtime->m_revision = this->m_next_revision++;
            this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        }
    }

    void Assembly::bind_parents()
    {
        const std::weak_ptr<const Assembly> owner = this->weak_from_this();
        for (const auto &[name, part] : this->m_parts)
        {
            part->bind_parent(owner);
        }
        for (const auto &[name, instance] : this->m_instances)
        {
            instance->bind_parent(owner);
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

    void Assembly::clear_runtimes()
    {
        this->m_runtimes.clear();
        for (const auto &[name, part] : this->m_parts)
        {
            part->clear_runtimes();
        }
        for (const auto &[name, instance] : this->m_instances)
        {
            instance->clear_runtimes();
        }
        for (const auto &[name, reference_point] : this->m_reference_points)
        {
            reference_point->clear_runtimes();
        }
        for (const auto &[name, load] : this->m_loads)
        {
            load->clear_runtimes();
        }
        for (const auto &[name, constraint] : this->m_constraints)
        {
            constraint->clear_runtimes();
        }
        for (const auto &[name, boundary] : this->m_boundaries)
        {
            boundary->clear_runtimes();
        }
    }
} // namespace torchfea
