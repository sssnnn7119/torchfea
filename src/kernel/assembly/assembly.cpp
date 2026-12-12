#include "assembly/assembly.h"

#include <algorithm>
#include <stdexcept>

namespace torchfea
{

    std::shared_ptr<Assembly> AssemblyDefinition::create_component() const
    {
        auto definition = this->weak_from_this().lock();
        if (!definition)
        {
            definition = std::make_shared<AssemblyDefinition>(*this);
        }
        return std::shared_ptr<Assembly>(new Assembly(std::move(definition)));
    }

    AssemblyRuntime::AssemblyRuntime(BuildKey, Assembly &p_assembly, const torch::Device p_device)
        : m_assembly(p_assembly)
    {
        this->m_device = p_device;
    }

    AssemblyRuntime::AssemblyRuntime(const AssemblyRuntime &p_source)
        : Runtime(p_source), m_assembly(p_source.m_assembly), m_revision(p_source.m_revision),
          m_state(p_source.m_state)
    {
        for (const auto &[name, load] : p_source.m_loads_runtime)
        {
            this->m_loads_runtime.emplace(name, load->create_worker_runtime());
        }
    }

    std::pair<int64_t, int64_t> AssemblyRuntime::get_rgc_slice(const std::string &p_name) const
    {
        return this->m_state.m_slices.at(p_name);
    }

    const PartRuntime &AssemblyRuntime::get_part(const std::string &p_name) const
    {
        return *this->get_part_runtime(p_name);
    }

    std::shared_ptr<const PartRuntime> AssemblyRuntime::get_part_runtime(const std::string &p_name) const
    {
        return this->m_state.m_parts_runtime.at(p_name);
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
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == this->m_state.m_free.numel() &&
                        p_gc.scalar_type() == torch::kDouble &&
                        p_gc.device() == this->m_state.m_free.device(),
                    "Invalid reduced coordinates.");
        auto rgc =
            p_gc.new_zeros({this->m_state.m_inverse.numel()}).index_copy(0, this->m_state.m_free, p_gc);
        for (const auto &constraint : this->m_state.m_ordered_constraints_runtime)
        {
            rgc = constraint.get().modify_RGC(rgc);
        }
        return rgc.masked_fill(this->m_state.m_fixed, 0.);
    }

    torch::Tensor AssemblyRuntime::assemble_rgc_force(const torch::Tensor &p_gc) const
    {
        return this->_assemble(p_gc, false).m_force;
    }

    torch::Tensor AssemblyRuntime::assemble_gc_force(const torch::Tensor &p_gc) const
    {
        auto force = this->assemble_rgc_force(p_gc);
        if (!this->m_state.m_constraints_runtime.empty())
        {
            const auto rgc = this->gc_to_rgc(p_gc);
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
        return this->_assemble(p_gc, true);
    }

    System AssemblyRuntime::assemble_gc_system(const torch::Tensor &p_gc) const
    {
        auto full = this->assemble_rgc_system(p_gc);
        if (!this->m_state.m_constraints_runtime.empty())
        {
            const auto rgc = this->gc_to_rgc(p_gc);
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
        const auto rgc = this->gc_to_rgc(p_gc);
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

    void AssemblyRuntime::_number_dofs(const int64_t p_count)
    {
        auto &state = this->m_state;
        auto mask = torch::zeros({p_count}, torch::TensorOptions().device(this->m_device).dtype(torch::kBool));
        for (const auto &[name, instance] : state.m_instances_runtime)
        {
            instance->set_required_DoFs(mask);
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            load->set_required_DoFs(mask);
        }
        std::vector<std::reference_wrapper<const BaseConstraintRuntime>> pending;
        auto written = torch::zeros_like(mask);
        for (const auto &[name, constraint] : state.m_constraints_runtime)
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
            state.m_ordered_constraints_runtime.push_back(*ready);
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
            boundary->set_required_DoFs(mask);
            fixed.index_fill_(0, boundary->get_output_dofs(), true);
        }
        state.m_fixed = fixed;
        state.m_free = mask.numel() ? torch::nonzero(mask).flatten() : torch::empty({0}, mask.options().dtype(torch::kLong));
        state.m_inverse = mask.to(torch::kLong).cumsum(0).sub(1).masked_fill(~mask, -1);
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
        for (const auto &[name, instance] : this->m_state.m_instances_runtime)
        {
            append(*instance, false);
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            append(*load, true);
        }
        auto residual = torch::zeros_like(rgc);
        if (!indices.empty())
        {
            residual = residual.index_add(0, torch::cat(indices), torch::cat(forces));
        }
        return {residual,
                rows.empty() ? torch::empty({2, 0}, this->m_state.m_free.options()) : torch::cat(rows, 1),
                values.empty() ? rgc.slice(0, 0, 0) : torch::cat(values)};
    }

    Assembly::~Assembly() = default;

    std::shared_ptr<const AssemblyRuntime> Assembly::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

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
        const auto device = resolve_device(p_device);
        if (!this->m_runtimes.contains(device))
        {
            return this->_prepare_device(device);
        }
        return this->_get_prepared_runtime(device);
    }

    const AssemblyRuntime &Assembly::get_runtime(const torch::Device p_device) const
    {
        return *this->m_runtimes.at(resolve_device(p_device));
    }

    void Assembly::build_runtimes(const std::vector<torch::Device> &p_devices)
    {
        this->clear_runtimes();
        for (const auto device : p_devices)
        {
            this->get_runtime(device);
        }
    }

    void Assembly::bind_parents()
    {
        for (auto &[name, model] : this->m_parts)
        {
            model->bind_parent(this->weak_from_this());
        }
        for (auto &[name, model] : this->m_instances)
        {
            model->bind_parent(this->weak_from_this());
        }
        for (auto &[name, model] : this->m_reference_points)
        {
            model->bind_parent(this->weak_from_this());
        }
        for (auto &[name, model] : this->m_loads)
        {
            model->bind_parent(this->weak_from_this());
        }
        for (auto &[name, model] : this->m_constraints)
        {
            model->bind_parent(this->weak_from_this());
        }
        for (auto &[name, model] : this->m_boundaries)
        {
            model->bind_parent(this->weak_from_this());
        }
    }

    void Assembly::clear_runtimes()
    {
        this->m_runtimes.clear();
        for (auto &[name, model] : this->m_parts)
        {
            model->clear_runtimes();
        }
        for (auto &[name, model] : this->m_instances)
        {
            model->clear_runtimes();
        }
        for (auto &[name, model] : this->m_reference_points)
        {
            model->clear_runtimes();
        }
        for (auto &[name, model] : this->m_loads)
        {
            model->clear_runtimes();
        }
        for (auto &[name, model] : this->m_constraints)
        {
            model->clear_runtimes();
        }
        for (auto &[name, model] : this->m_boundaries)
        {
            model->clear_runtimes();
        }
    }

    Assembly::Assembly(std::shared_ptr<const AssemblyDefinition> p_definition) : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
        for (const auto &[name, part] : this->m_definiition->m_parts_def)
        {
            TORCH_CHECK(part, "Missing Part definition: ", name);
            this->m_parts.emplace(name, part->create_component());
        }
        for (const auto &[name, placement] : this->m_definiition->m_instances_def)
        {
            TORCH_CHECK(placement, "Missing Instance definition: ", name);
            if (!this->m_parts.contains(placement->m_part_name))
            {
                throw std::out_of_range("Unknown part for instance " + name + ": " + placement->m_part_name);
            }
            this->m_instances.emplace(name, placement->create_component(name));
        }
        for (const auto &[name, point] : this->m_definiition->m_reference_points_def)
        {
            TORCH_CHECK(point, "Missing ReferencePoint definition: ", name);
            this->m_reference_points.emplace(name, point->create_component());
        }
        for (const auto &[name, definition] : this->m_definiition->m_loads_def)
        {
            TORCH_CHECK(definition, "Missing load definition: ", name);
            this->m_loads.emplace(name, definition->create_component());
        }
        for (const auto &[name, definition] : this->m_definiition->m_constraints_def)
        {
            TORCH_CHECK(definition, "Missing constraint definition: ", name);
            this->m_constraints.emplace(name, definition->create_component());
        }
        for (const auto &[name, definition] : this->m_definiition->m_boundaries_def)
        {
            TORCH_CHECK(definition, "Missing boundary definition: ", name);
            this->m_boundaries.emplace(name, definition->create_component());
        }
    }

    AssemblyRuntime &Assembly::_prepare_device(const torch::Device p_device)
    {
        const auto runtime = std::make_shared<Runtime>(AssemblyRuntime::BuildKey{}, *this, p_device);
        auto &state = runtime->m_state;
        for (auto &[name, part] : this->m_parts)
        {
            state.m_parts_runtime.emplace(name, part->build_runtimes(p_device));
        }
        int64_t offset = 0;
        for (auto &[name, placement] : this->m_instances)
        {
            state.m_slices.emplace(name, std::pair{offset, offset});
            auto prepared = placement->build_runtimes(*runtime);
            const auto [it, inserted] = state.m_instances_runtime.emplace(name, std::move(prepared));
            offset += it->second->get_num_rgc_dofs();
            state.m_slices.at(name).second = offset;
        }
        for (auto &[name, point] : this->m_reference_points)
        {
            auto prepared = point->build_runtimes(*runtime);
            const auto [it, inserted] = state.m_reference_points_runtime.emplace(name, std::move(prepared));
            const auto &rp = it->second;
            TORCH_CHECK(
                state.m_slices.emplace(name, std::pair{offset, offset + rp->get_num_rgc_dofs()})
                    .second,
                "Duplicate coordinate owner: ", name);
            offset += rp->get_num_rgc_dofs();
        }
        for (auto &[name, load] : this->m_loads)
        {
            runtime->m_loads_runtime.emplace(name, load->build_runtimes(*runtime));
        }
        for (auto &[name, constraint] : this->m_constraints)
        {
            state.m_constraints_runtime.emplace(name, constraint->build_runtimes(*runtime));
        }
        for (auto &[name, boundary] : this->m_boundaries)
        {
            state.m_boundaries_runtime.emplace(name, boundary->build_runtimes(*runtime));
        }
        runtime->_number_dofs(offset);
        runtime->m_revision = this->m_next_revision++;
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return *runtime;
    }

    void Assembly::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected AssemblyParameters.");
        this->set_parameters(*parameters);
    }
} // namespace torchfea
