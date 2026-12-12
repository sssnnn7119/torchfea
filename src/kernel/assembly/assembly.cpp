#include "assembly/assembly.h"

#include <algorithm>
#include <limits>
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
        const auto assign = [&](const auto &p_runtimes, const auto *p_previous_runtimes)
        {
            for (const auto &[name, runtime] : p_runtimes)
            {
                const auto count = runtime->get_num_rgc_dofs();
                TORCH_CHECK(count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - offset),
                            "RGC range exceeds the LibTorch index limit for ", name);
                const auto end = offset + static_cast<int64_t>(count);
                runtime->m_rgc_slice = {offset, end};
                if (p_previous_runtimes)
                {
                    TORCH_CHECK(p_previous_runtimes->at(name)->get_rgc_slice() == runtime->m_rgc_slice,
                                "Inconsistent RGC ranges across devices for ", name);
                }
                offset = end;
            }
        };
        const auto *prior = p_previous ? &p_previous->m_state : nullptr;
        assign(state.m_instances_runtime, prior ? &prior->m_instances_runtime : nullptr);
        assign(state.m_reference_points_runtime, prior ? &prior->m_reference_points_runtime : nullptr);
        assign(this->m_loads_runtime, p_previous ? &p_previous->m_loads_runtime : nullptr);
        assign(state.m_constraints_runtime, prior ? &prior->m_constraints_runtime : nullptr);
        assign(state.m_boundaries_runtime, prior ? &prior->m_boundaries_runtime : nullptr);

        auto mask = torch::zeros({offset}, torch::kBool);
        for (const auto &[name, instance] : state.m_instances_runtime)
        {
            instance->set_required_DoFs(*this, mask);
        }
        for (const auto &[name, point] : state.m_reference_points_runtime)
        {
            point->set_required_DoFs(*this, mask);
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            load->set_required_DoFs(*this, mask);
        }

        // Sort by dependency before removing the dependent coordinates in reverse order.
        std::vector<std::string> pending;
        auto written = torch::zeros_like(mask);
        for (const auto &[name, constraint] : state.m_constraints_runtime)
        {
            constraint->build_dofs(*this);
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
            it->get().set_required_DoFs(*this, mask);
        }

        auto fixed = torch::zeros_like(mask);
        for (const auto &[name, boundary] : state.m_boundaries_runtime)
        {
            boundary->build_dofs(*this);
            boundary->set_required_DoFs(*this, mask);
            fixed.index_fill_(0, boundary->get_output_dofs(), true);
        }
        state.m_fixed = fixed.to(this->m_device);
        state.m_free = torch::nonzero(mask).flatten().to(this->m_device);
        state.m_inverse = mask.to(torch::kLong).cumsum(0).sub(1).masked_fill(~mask, -1).to(this->m_device);
        this->m_rgc = torch::zeros({offset}, state.m_free.options().dtype(torch::kDouble));
    }

    void AssemblyRuntime::_prepare_geometry()
    {
        for (const auto &[name, part] : this->m_state.m_parts_runtime)
        {
            part->prepare_geometry();
        }
        for (const auto &[name, instance] : this->m_state.m_instances_runtime)
        {
            instance->prepare_geometry();
        }
        for (const auto &[name, point] : this->m_state.m_reference_points_runtime)
        {
            point->prepare_geometry();
        }
        for (const auto &[name, load] : this->m_loads_runtime)
        {
            load->prepare_geometry(*this);
        }
        for (const auto &[name, constraint] : this->m_state.m_constraints_runtime)
        {
            constraint->prepare_geometry(*this);
        }
    }

    void Assembly::set_parameters(const ComponentParameters &p_parameters)
    {
        const auto *parameters = dynamic_cast<const Parameters *>(&p_parameters);
        TORCH_CHECK(parameters, "Expected AssemblyParameters.");
        this->m_parameters = parameters->clone();
    }

    std::shared_ptr<const AssemblyRuntime> Assembly::get_shared_runtime(torch::Device p_device) const
    {
        return this->m_runtimes.at(resolve_device(p_device));
    }

    Assembly::Assembly(std::shared_ptr<const AssemblyDefinition> p_definition) : m_definiition(std::move(p_definition)),
          m_parameters(this->m_definiition->m_parameters.detached())
    {
        const auto create = [](const auto &p_definitions, auto &p_models, const char *p_kind)
        {
            for (const auto &[name, definition] : p_definitions)
            {
                TORCH_CHECK(definition, "Missing ", p_kind, " definition: ", name);
                auto model = definition->create_component();
                TORCH_CHECK(model, "Missing ", p_kind, " model: ", name);
                p_models.emplace(name, std::move(model));
            }
        };
        const auto &definition = *this->m_definiition;
        create(definition.m_parts_def, this->m_parts, "Part");
        create(definition.m_instances_def, this->m_instances, "Instance");
        create(definition.m_reference_points_def, this->m_reference_points, "ReferencePoint");
        for (const auto &[name, instance] : this->m_instances)
        {
            const auto &part = instance->get_definition().m_part_name;
            if (!this->m_parts.contains(part))
            {
                throw std::out_of_range("Unknown part for instance " + name + ": " + part);
            }
            TORCH_CHECK(!this->m_reference_points.contains(name), "Duplicate coordinate owner: ", name);
        }
        create(definition.m_loads_def, this->m_loads, "load");
        create(definition.m_constraints_def, this->m_constraints, "constraint");
        create(definition.m_boundaries_def, this->m_boundaries, "boundary");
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
        const auto device = resolve_device(p_device);
        const auto existing = this->m_runtimes.find(device);
        return existing == this->m_runtimes.end() ? this->_prepare_device(device) : *existing->second;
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
        const std::weak_ptr<const Assembly> owner = this->weak_from_this();
        const auto bind = [&owner](const auto &p_components)
        {
            for (const auto &[name, model] : p_components)
            {
                model->bind_parent(owner);
            }
        };
        bind(this->m_parts);
        bind(this->m_instances);
        bind(this->m_reference_points);
        bind(this->m_loads);
        bind(this->m_constraints);
        bind(this->m_boundaries);
    }

    void Assembly::clear_runtimes()
    {
        this->m_runtimes.clear();
        const auto clear = [](const auto &p_components)
        {
            for (const auto &[name, model] : p_components)
            {
                model->clear_runtimes();
            }
        };
        clear(this->m_parts);
        clear(this->m_instances);
        clear(this->m_reference_points);
        clear(this->m_loads);
        clear(this->m_constraints);
        clear(this->m_boundaries);
    }

    AssemblyRuntime &Assembly::_prepare_device(const torch::Device p_device)
    {
        const auto runtime = std::shared_ptr<Runtime>(new Runtime(p_device));
        auto &state = runtime->m_state;
        const auto create = [p_device](const auto &p_models, auto &p_runtimes, const char *p_kind)
        {
            for (const auto &[name, model] : p_models)
            {
                auto child = model->create_runtime(p_device);
                TORCH_CHECK(child && child->get_device() == p_device, "Invalid ", p_kind, " runtime: ", name);
                p_runtimes.emplace(name, std::move(child));
            }
        };
        create(this->m_parts, state.m_parts_runtime, "Part");
        for (const auto &[name, instance] : this->m_instances)
        {
            const auto &part = state.m_parts_runtime.at(instance->get_definition().m_part_name);
            state.m_instances_runtime.emplace(name, instance->create_runtime(part));
        }
        create(this->m_reference_points, state.m_reference_points_runtime, "ReferencePoint");
        create(this->m_loads, runtime->m_loads_runtime, "load");
        create(this->m_constraints, state.m_constraints_runtime, "constraint");
        create(this->m_boundaries, state.m_boundaries_runtime, "boundary");

        runtime->_build_dofs(this->m_runtimes.empty() ? nullptr : this->m_runtimes.begin()->second.get());
        runtime->_prepare_geometry();
        runtime->m_revision = this->m_next_revision++;
        this->m_runtimes.insert_or_assign(runtime->get_device(), runtime);
        return *runtime;
    }
} // namespace torchfea
