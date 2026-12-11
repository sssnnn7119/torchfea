#include "assembly/assembly.h"

#include <algorithm>
#include <unordered_set>

namespace torchfea
{
    Assembly::Assembly(AssemblyDefinition p_definition,
                       std::map<std::string, std::shared_ptr<Part>> p_parts)
        : m_parts(std::move(p_parts)), m_definition(std::move(p_definition))
    {
        for (const auto &[name, part] : this->m_parts)
        {
            TORCH_CHECK(part, "Missing part: ", name);
        }
        for (const auto &[name, placement] : this->m_definition.m_instances)
        {
            TORCH_CHECK(placement.first && placement.second && placement.first->m_part,
                        "Provide instance definition, part and parameters: ", name);
            this->m_instances.emplace(name, std::make_unique<Instance>(name, *placement.first, *placement.second));
        }
        for (const auto &[name, point] : this->m_definition.m_reference_points)
        {
            TORCH_CHECK(point.first && point.second, "Provide reference-point definition and parameters: ", name);
            this->m_reference_points.emplace(name, std::make_unique<ReferencePoint>(*point.first, *point.second));
        }
        for (const auto &[name, definition] : this->m_definition.m_loads)
        {
            TORCH_CHECK(definition, "Missing load definition: ", name);
            auto model = definition->create_component();
            TORCH_CHECK(model, "Missing load model: ", name);
            this->m_loads.emplace(name, std::move(model));
        }
        for (const auto &[name, configuration] : this->m_definition.m_constraints)
        {
            const auto &[definition, parameters] = configuration;
            TORCH_CHECK(definition && parameters, "Provide constraint definition and parameters: ", name);
            auto model = definition->create_component(*parameters);
            TORCH_CHECK(model, "Missing constraint model: ", name);
            this->m_constraints.emplace(name, std::move(model));
        }
        for (const auto &[name, configuration] : this->m_definition.m_boundaries)
        {
            const auto &[definition, parameters] = configuration;
            TORCH_CHECK(definition && parameters, "Provide boundary definition and parameters: ", name);
            auto model = definition->create_component(*parameters);
            TORCH_CHECK(model, "Missing boundary model: ", name);
            this->m_boundaries.emplace(name, std::move(model));
        }
    }
    Assembly::~Assembly() = default;

    Part &Assembly::get_part(const std::string &p_name) const
    {
        return *this->m_parts.at(p_name);
    }

    Instance &Assembly::get_instance(const std::string &p_name) const
    {
        return *this->m_instances.at(p_name);
    }

    ReferencePoint &Assembly::get_reference_point(const std::string &p_name) const
    {
        return *this->m_reference_points.at(p_name);
    }

    BaseLoad &Assembly::get_load(const std::string &p_name) const
    {
        return *this->m_loads.at(p_name);
    }

    BaseConstraint &Assembly::get_constraint(const std::string &p_name) const
    {
        return *this->m_constraints.at(p_name);
    }

    BaseBoundary &Assembly::get_boundary(const std::string &p_name) const
    {
        return *this->m_boundaries.at(p_name);
    }

    AssemblyRuntime &Assembly::get_runtime(const torch::Device p_device)
    {
        const auto device = resolve_device(p_device);
        if (!this->m_runtimes.contains(device))
        {
            return this->_prepare_device(device);
        }
        return *this->m_runtimes.at(device);
    }

    const AssemblyRuntime &Assembly::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    void Assembly::build_runtimes(const std::vector<torch::Device> &p_devices)
    {
        this->_clear_runtimes();
        RuntimeBuild build;
        try
        {
            for (const auto requested : p_devices)
            {
                const auto device = resolve_device(requested);
                if (!this->m_runtimes.contains(device))
                {
                    this->m_runtimes.emplace(device, this->_build_runtime(device, build));
                }
            }
        }
        catch (...)
        {
            this->m_runtimes.clear();
            throw;
        }
        build.commit();
    }

    void Assembly::_clear_runtimes()
    {
        this->m_runtimes.clear();
        std::unordered_set<std::shared_ptr<Part>> parts;
        for (const auto &[name, part] : this->m_parts)
        {
            parts.insert(part);
        }
        for (const auto &[name, instance] : this->m_instances)
        {
            instance->clear_runtimes();
            parts.insert(instance->get_definition().m_part);
        }
        for (const auto &part : parts)
        {
            part->clear_runtimes();
        }
        for (const auto &[name, point] : this->m_reference_points)
        {
            point->clear_runtimes();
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

    AssemblyRuntime &Assembly::_prepare_device(const torch::Device p_device)
    {
        RuntimeBuild build;
        auto runtime = this->_build_runtime(p_device, build);
        this->m_runtimes.insert_or_assign(p_device, runtime);
        build.commit();
        return *runtime;
    }

    const PartRuntime &AssemblyRuntime::get_part(const std::string &p_name) const
    {
        return *this->m_state->m_parts_runtimes.at(p_name);
    }
    const ReferencePointRuntime &AssemblyRuntime::get_reference_point(const std::string &p_name) const
    {
        return *this->m_state->m_reference_points_runtimes.at(p_name);
    }
    const InstanceRuntime &AssemblyRuntime::get_instance(const std::string &p_name) const
    {
        return *this->m_state->m_instances_runtimes.at(p_name);
    }
    const BaseLoadRuntime &AssemblyRuntime::get_load(const std::string &p_name) const
    {
        return *this->m_loads_runtimes.at(p_name);
    }
    const BaseConstraintRuntime &AssemblyRuntime::get_constraint(const std::string &p_name) const
    {
        return *this->m_state->m_constraints_runtimes.at(p_name);
    }
    const BoundaryRuntime &AssemblyRuntime::get_boundary(const std::string &p_name) const
    {
        return *this->m_state->m_boundaries_runtimes.at(p_name);
    }
    std::pair<int64_t, int64_t> AssemblyRuntime::get_rgc_slice(const std::string &p_name) const
    {
        return this->m_state->m_slices.at(p_name);
    }
    AssemblyRuntime::AssemblyRuntime(BuildKey, Assembly &p_assembly, const torch::Device p_device)
        : m_assembly(p_assembly), m_state(std::make_shared<State>())
    {
        this->m_device = p_device;
    }

    std::shared_ptr<AssemblyRuntime> Assembly::_build_runtime(const torch::Device p_device, RuntimeBuild &p_build)
    {
        auto runtime = std::make_shared<AssemblyRuntime>(AssemblyRuntime::BuildKey{}, *this, p_device);
        auto &state = *runtime->m_state;
        for (const auto &[name, part] : this->m_parts)
        {
            state.m_parts_runtimes.emplace(name, part->build_runtimes(p_device, p_build));
        }
        int64_t offset = 0;
        for (const auto &[name, placement] : this->m_instances)
        {
            state.m_slices.emplace(name, std::pair{offset, offset});
            auto prepared = placement->build_runtimes(*runtime, p_build);
            const auto [it, inserted] = state.m_instances_runtimes.emplace(name, std::move(prepared));
            offset += it->second->get_num_rgc_dofs();
            state.m_slices.at(name).second = offset;
        }
        for (const auto &[name, point] : this->m_reference_points)
        {
            auto prepared = point->build_runtimes(*runtime, p_build);
            const auto [it, inserted] = state.m_reference_points_runtimes.emplace(name, std::move(prepared));
            const auto &rp = it->second;
            TORCH_CHECK(
                state.m_slices.emplace(name, std::pair{offset, offset + rp->get_num_rgc_dofs()})
                    .second,
                "Duplicate coordinate owner: ", name);
            offset += rp->get_num_rgc_dofs();
        }
        for (const auto &[name, load] : this->m_loads)
        {
            runtime->m_loads_runtimes.emplace(name, load->build_runtimes(*runtime, p_build));
        }
        for (const auto &[name, constraint] : this->m_constraints)
        {
            state.m_constraints_runtimes.emplace(name, constraint->build_runtimes(*runtime, p_build));
        }
        for (const auto &[name, boundary] : this->m_boundaries)
        {
            state.m_boundaries_runtimes.emplace(name, boundary->build_runtimes(*runtime, p_build));
        }
        runtime->_number_dofs(offset);
        runtime->m_revision = this->m_next_revision++;
        return runtime;
    }

    void AssemblyRuntime::_number_dofs(const int64_t p_count)
    {
        auto &state = *this->m_state;
        auto mask = torch::zeros({p_count}, torch::TensorOptions().device(this->m_device).dtype(torch::kBool));
        for (const auto &[name, instance] : state.m_instances_runtimes)
        {
            instance->set_required_DoFs(mask);
        }
        for (const auto &[name, load] : this->m_loads_runtimes)
        {
            load->set_required_DoFs(mask);
        }
        std::vector<std::reference_wrapper<const BaseConstraintRuntime>> pending;
        auto written = torch::zeros_like(mask);
        for (const auto &[name, constraint] : state.m_constraints_runtimes)
        {
            const auto outputs = constraint->get_output_dofs();
            TORCH_CHECK(!written.index_select(0, outputs).any().item<bool>() &&
                            std::get<0>(torch::_unique(outputs)).numel() == outputs.numel(),
                        "Repeated dependent coordinate: ", name);
            written.index_fill_(0, outputs, true);
            pending.emplace_back(*constraint);
        }
        while (!pending.empty())
        {
            const auto ready =
                std::find_if(pending.begin(), pending.end(),
                             [&](const auto &p_constraint)
                             {
                                 return !written.index_select(0, p_constraint.get().get_input_dofs())
                                             .any()
                                             .template item<bool>();
                             });
            TORCH_CHECK(ready != pending.end(), "Cyclic constraint dependencies.");
            written.index_fill_(0, ready->get().get_output_dofs(), false);
            state.m_constraint_order.push_back(*ready);
            pending.erase(ready);
        }
        for (auto it = state.m_constraint_order.rbegin(); it != state.m_constraint_order.rend(); ++it)
        {
            it->get().set_required_DoFs(mask);
        }
        auto fixed = torch::zeros_like(mask);
        for (const auto &[name, boundary] : state.m_boundaries_runtimes)
        {
            boundary->set_required_DoFs(mask);
            fixed.index_fill_(0, boundary->get_output_dofs(), true);
        }
        state.m_fixed = fixed;
        state.m_free = mask.numel() ? torch::nonzero(mask).flatten() : torch::empty({0}, mask.options().dtype(torch::kLong));
        state.m_inverse = mask.to(torch::kLong).cumsum(0).sub(1).masked_fill(~mask, -1);
    }
    AssemblyRuntime::AssemblyRuntime(const AssemblyRuntime &p_source)
        : Runtime(p_source), m_assembly(p_source.m_assembly), m_revision(p_source.m_revision),
          m_state(p_source.m_state)
    {
        for (const auto &[name, load] : p_source.m_loads_runtimes)
        {
            this->m_loads_runtimes.emplace(name, load->create_worker_runtime());
        }
    }
    void AssemblyRuntime::apply(const WorkCondition *p_start, const WorkCondition &p_target,
                                const double p_alpha)
    {
        TORCH_CHECK(p_alpha >= 0 && p_alpha <= 1, "Load increment must lie in [0,1].");
        TORCH_CHECK(p_target.m_load_parameters.size() == this->m_loads_runtimes.size(),
                    "Provide parameters for every load.");
        std::vector<std::pair<BaseLoadRuntime *, std::shared_ptr<const LoadParameters>>> values;
        for (const auto &[name, load] : this->m_loads_runtimes)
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
    torch::Tensor AssemblyRuntime::get_initial_gc() const
    {
        return torch::zeros({this->m_state->m_free.numel()},
                            this->m_state->m_free.options().dtype(torch::kDouble));
    }
    torch::Tensor AssemblyRuntime::gc_to_rgc(const torch::Tensor &p_gc) const
    {
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == this->m_state->m_free.numel() &&
                        p_gc.scalar_type() == torch::kDouble &&
                        p_gc.device() == this->m_state->m_free.device(),
                    "Invalid reduced coordinates.");
        auto rgc =
            p_gc.new_zeros({this->m_state->m_inverse.numel()}).index_copy(0, this->m_state->m_free, p_gc);
        for (const auto &constraint : this->m_state->m_constraint_order)
        {
            rgc = constraint.get().modify_RGC(rgc);
        }
        return rgc.masked_fill(this->m_state->m_fixed, 0.);
    }
    System AssemblyRuntime::_assemble(const torch::Tensor &p_gc, const bool p_tangent) const
    {
        const auto rgc = this->gc_to_rgc(p_gc);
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
                auto response = p_provider.get_force_and_tangent(rgc);
                force = std::move(response.m_force);
                rows.push_back(response.m_indices);
                values.push_back(p_external ? -response.m_values : response.m_values);
            }
            else
            {
                force = p_provider.get_force(rgc);
            }
            indices.push_back(force.m_indices);
            forces.push_back(p_external ? -force.m_values : force.m_values);
        };
        for (const auto &[name, instance] : this->m_state->m_instances_runtimes)
        {
            append(*instance, false);
        }
        for (const auto &[name, load] : this->m_loads_runtimes)
        {
            append(*load, true);
        }
        auto residual = torch::zeros_like(rgc);
        if (!indices.empty())
        {
            residual = residual.index_add(0, torch::cat(indices), torch::cat(forces));
        }
        return {residual,
                rows.empty() ? torch::empty({2, 0}, this->m_state->m_free.options()) : torch::cat(rows, 1),
                values.empty() ? rgc.slice(0, 0, 0) : torch::cat(values)};
    }
    torch::Tensor AssemblyRuntime::assemble_rgc_force(const torch::Tensor &p_gc) const
    {
        return this->_assemble(p_gc, false).m_force;
    }
    torch::Tensor AssemblyRuntime::assemble_gc_force(const torch::Tensor &p_gc) const
    {
        auto force = this->assemble_rgc_force(p_gc);
        if (!this->m_state->m_constraints_runtimes.empty())
        {
            const auto rgc = this->gc_to_rgc(p_gc);
            force = force.masked_fill(this->m_state->m_fixed, 0.);
            torch::Tensor indices;
            torch::Tensor values;
            for (auto it = this->m_state->m_constraint_order.rbegin(); it != this->m_state->m_constraint_order.rend();
                 ++it)
            {
                it->get().modify_R_K(rgc, force, indices, values);
            }
        }
        return force.index_select(0, this->m_state->m_free);
    }
    System AssemblyRuntime::assemble_rgc_system(const torch::Tensor &p_gc) const
    {
        return this->_assemble(p_gc, true);
    }
    System AssemblyRuntime::assemble_gc_system(const torch::Tensor &p_gc) const
    {
        auto full = this->assemble_rgc_system(p_gc);
        if (!this->m_state->m_constraints_runtimes.empty())
        {
            const auto rgc = this->gc_to_rgc(p_gc);
            full.m_force = full.m_force.masked_fill(this->m_state->m_fixed, 0.);
            const auto keep = ~this->m_state->m_fixed.index({full.m_indices}).any(0);
            full.m_indices = full.m_indices.index({torch::indexing::Slice(), keep});
            full.m_values = full.m_values.index({keep});
            for (auto it = this->m_state->m_constraint_order.rbegin(); it != this->m_state->m_constraint_order.rend();
                 ++it)
            {
                it->get().modify_R_K(rgc, full.m_force, full.m_indices, full.m_values);
            }
        }
        const auto indices = this->m_state->m_inverse.index({full.m_indices});
        const auto keep = (indices[0] >= 0) & (indices[1] >= 0);
        return {full.m_force.index_select(0, this->m_state->m_free),
                indices.index({torch::indexing::Slice(), keep}), full.m_values.index({keep})};
    }
    torch::Tensor AssemblyRuntime::total_potential_energy(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->gc_to_rgc(p_gc);
        auto energy = p_gc.new_zeros({});
        for (const auto &[name, instance] : this->m_state->m_instances_runtimes)
        {
            energy = energy + instance->get_potential_energy(rgc);
        }
        for (const auto &[name, load] : this->m_loads_runtimes)
        {
            energy = energy - load->get_potential_energy(rgc);
        }
        return energy;
    }

} // namespace torchfea
