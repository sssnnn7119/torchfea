#include "model/assembler.h"

#include <algorithm>
#include <unordered_set>

namespace torchfea
{
    Assembler::Assembler(const Assembly &p_assembly, std::map<std::string, std::shared_ptr<Part>> p_parts,
                         torch::Device p_device)
        : m_assembly(p_assembly), m_parts(std::move(p_parts)), m_device(p_device)
    {
    }
    const ReferencePoint &Assembler::get_reference_point(const std::string &p_name) const
    {
        return *this->m_runtime.m_points.at(p_name);
    }
    const Part &Assembler::get_part(const std::string &p_name) const
    {
        const auto &part = this->m_parts.at(p_name);
        TORCH_CHECK(part, "Missing part: ", p_name);
        return *part;
    }
    const Instance &Assembler::get_instance(const std::string &p_name) const
    {
        return *this->m_runtime.m_instances.at(p_name);
    }
    std::pair<int64_t, int64_t> Assembler::get_rgc_slice(const std::string &p_name) const
    {
        return this->m_runtime.m_slices.at(p_name);
    }
    void Assembler::_build()
    {
        std::unordered_set<const Part *> prepared_parts;
        for (const auto &[name, part] : this->m_parts)
        {
            TORCH_CHECK(part, "Missing part: ", name);
            if (prepared_parts.insert(part.get()).second)
            {
                part->update(this->m_device);
            }
        }
        const auto &definition = this->m_assembly.get_definition();
        int64_t offset = 0;
        for (const auto &[name, placement] : definition.m_instances)
        {
            TORCH_CHECK(placement.first && placement.second && placement.first->m_part,
                        "Provide instance definition, part and parameters: ", name);
            if (prepared_parts.insert(placement.first->m_part.get()).second)
            {
                placement.first->m_part->update(this->m_device);
            }
            auto instance = std::make_unique<Instance>(name, *placement.first, *placement.second);
            const auto [it, inserted] = this->m_runtime.m_instances.emplace(name, std::move(instance));
            this->m_runtime.m_slices.emplace(name, std::pair{offset, offset});
            it->second->update(*this);
            offset += it->second->get_num_rgc_dofs();
            this->m_runtime.m_slices.at(name).second = offset;
        }
        for (const auto &[name, point] : definition.m_reference_points)
        {
            TORCH_CHECK(point.first && point.second,
                        "Provide reference-point definition and parameters: ", name);
            auto point_component = std::make_unique<ReferencePoint>(*point.first, *point.second);
            const auto [it, inserted] = this->m_runtime.m_points.emplace(name, std::move(point_component));
            const auto &rp = it->second;
            rp->update(*this);
            TORCH_CHECK(
                this->m_runtime.m_slices.emplace(name, std::pair{offset, offset + rp->get_num_rgc_dofs()})
                    .second,
                "Duplicate coordinate owner: ", name);
            offset += rp->get_num_rgc_dofs();
        }
        const auto options = torch::TensorOptions().device(this->m_device);
        auto mask = torch::zeros({offset}, options.dtype(torch::kBool));
        for (const auto &[name, instance] : this->m_runtime.m_instances)
        {
            instance->set_required_DoFs(mask);
        }
        for (const auto &[name, target] : definition.m_loads)
        {
            TORCH_CHECK(target, "Missing load definition: ", name);
            auto load = target->build();
            TORCH_CHECK(load, "Empty load factory: ", name);
            load->update(*this);
            load->set_required_DoFs(mask);
            this->m_runtime.m_loads.emplace(name, std::move(load));
        }
        std::vector<std::unique_ptr<BaseConstraint>> pending;
        auto written = torch::zeros_like(mask);
        for (const auto &[name, configuration] : definition.m_constraints)
        {
            const auto &[target, parameters] = configuration;
            TORCH_CHECK(target && parameters, "Provide constraint definition and parameters: ", name);
            auto constraint = target->build();
            TORCH_CHECK(constraint, "Empty constraint factory: ", name);
            constraint->set_parameters(*parameters);
            constraint->update(*this);
            const auto outputs = constraint->get_output_dofs();
            TORCH_CHECK(!written.index_select(0, outputs).any().item<bool>() &&
                            std::get<0>(torch::_unique(outputs)).numel() == outputs.numel(),
                        "Repeated dependent coordinate: ", name);
            written.index_fill_(0, outputs, true);
            pending.push_back(std::move(constraint));
        }
        while (!pending.empty())
        {
            const auto ready =
                std::find_if(pending.begin(), pending.end(),
                             [&](const auto &p_constraint)
                             {
                                 return !written.index_select(0, p_constraint->get_input_dofs())
                                             .any()
                                             .template item<bool>();
                             });
            TORCH_CHECK(ready != pending.end(), "Cyclic constraint dependencies.");
            written.index_fill_(0, (*ready)->get_output_dofs(), false);
            this->m_runtime.m_constraints.push_back(std::move(*ready));
            pending.erase(ready);
        }
        for (auto it = this->m_runtime.m_constraints.rbegin(); it != this->m_runtime.m_constraints.rend();
             ++it)
        {
            (*it)->set_required_DoFs(mask);
        }
        auto fixed = torch::zeros_like(mask);
        for (const auto &[name, configuration] : definition.m_boundaries)
        {
            const auto &[target, parameters] = configuration;
            TORCH_CHECK(target && parameters, "Provide boundary definition and parameters: ", name);
            auto boundary = target->build();
            TORCH_CHECK(boundary, "Empty boundary factory: ", name);
            boundary->set_parameters(*parameters);
            boundary->update(*this);
            boundary->set_required_DoFs(mask);
            fixed.index_fill_(0, boundary->get_output_dofs(), true);
            this->m_runtime.m_boundaries.push_back(std::move(boundary));
        }
        this->m_runtime.m_fixed = fixed;
        this->m_runtime.m_free = torch::nonzero(mask).flatten();
        this->m_runtime.m_inverse = mask.to(torch::kLong).cumsum(0).sub(1).masked_fill(~mask, -1);
    }
    void Assembler::update()
    {
        Assembler next(this->m_assembly, this->m_parts, this->m_device);
        next._build();
        this->m_runtime = std::move(next.m_runtime);
        ++this->m_revision;
    }
    void Assembler::apply(const WorkCondition *p_start, const WorkCondition &p_target, const double p_alpha)
    {
        TORCH_CHECK(p_alpha >= 0 && p_alpha <= 1, "Load increment must lie in [0,1].");
        TORCH_CHECK(p_target.m_load_parameters.size() == this->m_runtime.m_loads.size(),
                    "Provide parameters for every load.");
        std::vector<std::pair<BaseLoad *, std::shared_ptr<const LoadParameters>>> values;
        for (const auto &[name, load] : this->m_runtime.m_loads)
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
            load->set_parameters(*parameters);
        }
    }
    torch::Tensor Assembler::get_initial_gc() const
    {
        return torch::zeros({this->m_runtime.m_free.numel()},
                            this->m_runtime.m_free.options().dtype(torch::kDouble));
    }
    torch::Tensor Assembler::gc_to_rgc(const torch::Tensor &p_gc) const
    {
        TORCH_CHECK(p_gc.dim() == 1 && p_gc.numel() == this->m_runtime.m_free.numel() &&
                        p_gc.scalar_type() == torch::kDouble &&
                        p_gc.device() == this->m_runtime.m_free.device(),
                    "Invalid reduced coordinates.");
        auto rgc =
            p_gc.new_zeros({this->m_runtime.m_inverse.numel()}).index_copy(0, this->m_runtime.m_free, p_gc);
        for (const auto &constraint : this->m_runtime.m_constraints)
        {
            rgc = constraint->modify_RGC(rgc);
        }
        return rgc.masked_fill(this->m_runtime.m_fixed, 0.);
    }
    System Assembler::_assemble(const torch::Tensor &p_gc, const bool p_tangent) const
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
        for (const auto &[name, instance] : this->m_runtime.m_instances)
        {
            append(*instance, false);
        }
        for (const auto &[name, load] : this->m_runtime.m_loads)
        {
            append(*load, true);
        }
        auto residual = torch::zeros_like(rgc);
        if (!indices.empty())
        {
            residual = residual.index_add(0, torch::cat(indices), torch::cat(forces));
        }
        return {residual,
                rows.empty() ? torch::empty({2, 0}, this->m_runtime.m_free.options()) : torch::cat(rows, 1),
                values.empty() ? rgc.slice(0, 0, 0) : torch::cat(values)};
    }
    torch::Tensor Assembler::assemble_rgc_force(const torch::Tensor &p_gc) const
    {
        return this->_assemble(p_gc, false).m_force;
    }
    torch::Tensor Assembler::assemble_gc_force(const torch::Tensor &p_gc) const
    {
        auto force = this->assemble_rgc_force(p_gc);
        if (!this->m_runtime.m_constraints.empty())
        {
            const auto rgc = this->gc_to_rgc(p_gc);
            force = force.masked_fill(this->m_runtime.m_fixed, 0.);
            torch::Tensor indices;
            torch::Tensor values;
            for (auto it = this->m_runtime.m_constraints.rbegin(); it != this->m_runtime.m_constraints.rend();
                 ++it)
            {
                (*it)->modify_R_K(rgc, force, indices, values);
            }
        }
        return force.index_select(0, this->m_runtime.m_free);
    }
    System Assembler::assemble_rgc_system(const torch::Tensor &p_gc) const
    {
        return this->_assemble(p_gc, true);
    }
    System Assembler::assemble_gc_system(const torch::Tensor &p_gc) const
    {
        auto full = this->assemble_rgc_system(p_gc);
        if (!this->m_runtime.m_constraints.empty())
        {
            const auto rgc = this->gc_to_rgc(p_gc);
            full.m_force = full.m_force.masked_fill(this->m_runtime.m_fixed, 0.);
            const auto keep = ~this->m_runtime.m_fixed.index({full.m_indices}).any(0);
            full.m_indices = full.m_indices.index({torch::indexing::Slice(), keep});
            full.m_values = full.m_values.index({keep});
            for (auto it = this->m_runtime.m_constraints.rbegin(); it != this->m_runtime.m_constraints.rend();
                 ++it)
            {
                (*it)->modify_R_K(rgc, full.m_force, full.m_indices, full.m_values);
            }
        }
        const auto indices = this->m_runtime.m_inverse.index({full.m_indices});
        const auto keep = (indices[0] >= 0) & (indices[1] >= 0);
        return {full.m_force.index_select(0, this->m_runtime.m_free),
                indices.index({torch::indexing::Slice(), keep}), full.m_values.index({keep})};
    }
    torch::Tensor Assembler::total_potential_energy(const torch::Tensor &p_gc) const
    {
        const auto rgc = this->gc_to_rgc(p_gc);
        auto energy = p_gc.new_zeros({});
        for (const auto &[name, instance] : this->m_runtime.m_instances)
        {
            energy = energy + instance->get_potential_energy(rgc);
        }
        for (const auto &[name, load] : this->m_runtime.m_loads)
        {
            energy = energy - load->get_potential_energy(rgc);
        }
        return energy;
    }
}  // namespace torchfea
