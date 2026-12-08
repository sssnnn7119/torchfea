#include "model/assembly.h"

#include "detail/tensor_graph.h"

#include <algorithm>
#include <iostream>
#include <map>
#include <numeric>
#include <ranges>
#include <set>

namespace torchfea
{
    using torch::indexing::Slice;
    Assembly::Assembly(torch::Device p_device)
        : m_device(torch::zeros({1}, p_device).device()), m_self(this, [](Assembly *) {})
    {
    }
    void Assembly::Initializer::_sort_objects([[maybe_unused]] const Assembly &p_assembly)
    {
        // The registries already iterate in the lexical order requested by Python.
    }
    void Assembly::Initializer::_initialize_instance_with_part(Assembly &p_assembly)
    {
        for (const auto &ins : p_assembly.m_instances | std::views::values)
        {
            const auto &part_name = ins->m_part_name;
            if (!p_assembly.m_parts.contains(part_name))
            {
                throw std::invalid_argument("Part '" + part_name + "' not found for instance.");
            }
            ins->m_part = p_assembly.m_parts.at(part_name);
            ins->m_RGC_requirements = ins->m_part->m_nodes.sizes().vec();
        }
    }
    void Assembly::Initializer::_initialize_RGC(Assembly &p_assembly)
    {
        p_assembly.m_RGC.clear();
        p_assembly.m_RGC_remain_index.clear();
        p_assembly.m_RGC_list_indexStart = {0};
        p_assembly.m_RGC_size.clear();
        for (const auto &ins : p_assembly.m_instances | std::views::values)
        {
            const auto RGC_index = p_assembly._allocate_RGC(ins->m_RGC_requirements);
            ins->set_RGC_index(RGC_index);
        }
        for (const auto &rp : p_assembly.m_reference_points | std::views::values)
        {
            const auto RGC_index = p_assembly._allocate_RGC(rp->m_RGC_requirements);
            rp->set_RGC_index(RGC_index);
            p_assembly.m_RGC[RGC_index][-1] = 1e-5;
        }
        for (const auto &f : p_assembly.m_loads | std::views::values)
        {
            const auto RGC_index = p_assembly._allocate_RGC(f->m_RGC_requirements);
            f->set_RGC_index(RGC_index);
        }
        for (const auto &c : p_assembly.m_constraints | std::views::values)
        {
            const auto RGC_index = p_assembly._allocate_RGC(c->m_RGC_requirements);
            c->set_RGC_index(RGC_index);
        }
        for (const auto &b : p_assembly.m_boundarys | std::views::values)
        {
            const auto RGC_index = p_assembly._allocate_RGC(b->m_RGC_requirements);
            b->set_RGC_index(RGC_index);
        }
    }
    void Assembly::Initializer::_initialize_objects(Assembly &p_assembly)
    {
        for (const auto &part : p_assembly.m_parts | std::views::values)
        {
            part->initialize();
        }
        for (const auto &ins : p_assembly.m_instances | std::views::values)
        {
            ins->initialize(p_assembly);
        }
        for (const auto &f : p_assembly.m_loads | std::views::values)
        {
            f->initialize(p_assembly);
        }
        for (const auto &c : p_assembly.m_constraints | std::views::values)
        {
            c->initialize(p_assembly);
        }
        for (const auto &b : p_assembly.m_boundarys | std::views::values)
        {
            b->initialize(p_assembly);
        }
    }
    void Assembly::Initializer::_initialize_enabled_objects(Assembly &p_assembly)
    {
        p_assembly.m_instances_enabled.clear();
        for (const auto &ins : p_assembly.m_instances | std::views::values)
        {
            if (ins->m_enabled.value_or(true))
            {
                p_assembly.m_instances_enabled.push_back(ins);
                ins->m_enabled = true;
            }
        }
        p_assembly.m_loads_enabled.clear();
        for (const auto &f : p_assembly.m_loads | std::views::values)
        {
            if (f->m_enabled.value_or(true))
            {
                p_assembly.m_loads_enabled.push_back(f);
                f->m_enabled = true;
            }
        }
        for (const auto &c : p_assembly.m_constraints | std::views::values)
        {
            if (!c->m_enabled.has_value())
            {
                c->m_enabled = true;
            }
        }
        p_assembly.m_boundarys_enabled.clear();
        for (const auto &b : p_assembly.m_boundarys | std::views::values)
        {
            if (b->m_enabled.value_or(true))
            {
                p_assembly.m_boundarys_enabled.push_back(b);
                b->m_enabled = true;
            }
        }
    }
    void Assembly::Initializer::initialize(Assembly &p_assembly)
    {
        _sort_objects(p_assembly);
        _initialize_instance_with_part(p_assembly);
        _initialize_RGC(p_assembly);
        _initialize_objects(p_assembly);
        _initialize_enabled_objects(p_assembly);
    }
    void Assembly::initialize()
    {
        Initializer::initialize(*this);
        this->define_required_DoFs();
    }
    int64_t Assembly::_allocate_RGC(const std::vector<int64_t> &p_size)
    {
        const auto index_now = this->m_RGC.size();
        this->m_RGC.push_back(torch::randn(p_size, this->m_device) * 0);
        this->m_RGC_remain_index.push_back(torch::zeros(p_size, torch::kBool));
        this->m_RGC_size.push_back(p_size);
        this->m_RGC_list_indexStart.push_back(
            this->m_RGC_list_indexStart.back() +
            std::accumulate(p_size.begin(), p_size.end(), int64_t{1}, std::multiplies<>()));
        return index_now;
    }
    void Assembly::_build_constraint_execution_plan()
    {
        std::map<std::string, std::shared_ptr<BaseConstraint>> enabled;
        for (const auto &item : this->m_constraints)
        {
            if (item.second->m_enabled.value_or(false))
            {
                enabled.emplace(item.first, item.second);
            }
        }
        std::vector<std::string> names;
        for (const auto &name : enabled | std::views::keys)
        {
            names.push_back(name);
        }
        std::map<std::string, std::set<std::string>> graph;
        std::map<std::string, int64_t> indegree;
        for (const auto &name : names)
        {
            graph[name] = {};
            indegree[name] = 0;
        }
        std::vector<torch::Tensor> output_dofs;
        for (const auto &constraint : enabled | std::views::values)
        {
            output_dofs.push_back(constraint->get_output_dofs());
        }
        auto written = output_dofs.empty() ? torch::empty({0}, torch::kLong) : torch::cat(output_dofs);
        std::vector<int64_t> counts;
        for (const auto &dofs : output_dofs)
        {
            counts.push_back(dofs.numel());
        }
        auto owners =
            torch::repeat_interleave(torch::arange(static_cast<int64_t>(names.size()), torch::kLong),
                                     torch::tensor(counts, torch::kLong));
        const auto permutation = torch::argsort(written, true, 0);
        written = written.index({permutation});
        owners = owners.index({permutation});
        const auto duplicates = torch::nonzero((written.slice(0, 1) == written.slice(0, 0, -1)) &
                                               (owners.slice(0, 1) != owners.slice(0, 0, -1)))
                                    .flatten();
        if (duplicates.numel())
        {
            const auto index = duplicates[0].item<int64_t>();
            throw std::invalid_argument(c10::str("Dependent DoF ", written[index].item<int64_t>(),
                                                 " is written by both constraints '",
                                                 names[owners[index].item<int64_t>()], "' and '",
                                                 names[owners[index + 1].item<int64_t>()], "'."));
        }
        for (const auto &item : enabled)
        {
            const auto &consumer = item.first;
            const auto &constraint = item.second;
            auto dofs = constraint->get_input_dofs();
            if (!dofs.numel() || !written.numel())
            {
                continue;
            }
            dofs = std::get<0>(dofs.sort());
            dofs = dofs.index(
                {torch::cat({torch::ones({1}, torch::kBool), dofs.slice(0, 1) != dofs.slice(0, 0, -1)})});
            auto positions = torch::searchsorted(written, dofs);
            const auto in_bounds = positions < written.numel();
            positions = positions.index({in_bounds});
            dofs = dofs.index({in_bounds});
            const auto matches = positions.index({written.index({positions}) == dofs});
            const auto producers =
                torch::nonzero(torch::bincount(owners.index({matches}), {}, names.size())).flatten();
            for (const auto &producer_index : producers.unbind())
            {
                const auto &producer = names[producer_index.item<int64_t>()];
                if (producer != consumer)
                {
                    graph[producer].insert(consumer);
                    ++indegree[consumer];
                }
            }
        }
        std::vector<std::string> ready;
        for (const auto &name : names)
        {
            if (indegree[name] == 0)
            {
                ready.push_back(name);
            }
        }
        std::sort(ready.begin(), ready.end());
        std::vector<std::string> order;
        while (!ready.empty())
        {
            const auto name = ready.front();
            ready.erase(ready.begin());
            order.push_back(name);
            for (const auto &target : graph[name])
            {
                --indegree[target];
                if (indegree[target] == 0)
                {
                    ready.push_back(target);
                }
            }
            std::sort(ready.begin(), ready.end());
        }
        if (order.size() != names.size())
        {
            std::string cyclic;
            for (const auto &name : names)
            {
                if (indegree[name] > 0)
                {
                    cyclic += (cyclic.empty() ? "" : ", ") + name;
                }
            }
            throw std::invalid_argument("Kinematic constraint dependency cycle detected among: " + cyclic);
        }
        this->m_constraints_forward.clear();
        for (const auto &name : order)
        {
            this->m_constraints_forward.push_back(enabled.at(name));
        }
        this->m_constraints_backward.assign(this->m_constraints_forward.rbegin(),
                                            this->m_constraints_forward.rend());
    }
    void Assembly::define_required_DoFs()
    {
        Initializer::_initialize_enabled_objects(*this);
        this->_build_constraint_execution_plan();
        this->m_RGC_remain_index.clear();
        for (const auto &size : this->m_RGC_size)
        {
            this->m_RGC_remain_index.push_back(torch::zeros(size, torch::kBool));
        }
        for (const auto &ins : this->m_instances_enabled)
        {
            this->m_RGC_remain_index = ins->set_required_DoFs(this->m_RGC_remain_index);
        }
        for (const auto &f : this->m_loads_enabled)
        {
            this->m_RGC_remain_index = f->set_required_DoFs(this->m_RGC_remain_index);
        }
        for (const auto &c : this->m_constraints_backward)
        {
            this->m_RGC_remain_index = c->set_required_DoFs(this->m_RGC_remain_index);
        }
        for (const auto &b : this->m_boundarys_enabled)
        {
            this->m_RGC_remain_index = b->set_required_DoFs(this->m_RGC_remain_index);
        }
        std::vector<torch::Tensor> flattened;
        for (const auto &index : this->m_RGC_remain_index)
        {
            flattened.push_back(index.reshape(-1));
        }
        this->m_RGC_remain_index_flatten = torch::cat(flattened).to(this->m_device, torch::kBool);
        this->m_GC = this->_RGC2GC(this->m_RGC);
        this->m_GC_list_indexStart.clear();
        int64_t sum = 0;
        for (const auto &mask : this->m_RGC_remain_index)
        {
            sum += mask.sum().item<int64_t>();
            this->m_GC_list_indexStart.push_back(sum);
        }
        this->m_GC_list_indexStart.insert(this->m_GC_list_indexStart.begin(), 0);
    }
    void Assembly::reinitialize(const std::vector<torch::Tensor> &p_RGC)
    {
        this->m_RGC = p_RGC;
        this->m_GC = this->_RGC2GC(this->m_RGC);
        for (const auto &ins : this->m_instances_enabled)
        {
            ins->reinitialize(p_RGC);
        }
        for (const auto &l : this->m_loads_enabled)
        {
            l->reinitialize(p_RGC);
        }
        for (const auto &c : this->m_constraints_forward)
        {
            c->reinitialize(p_RGC);
        }
    }
    std::vector<torch::Tensor> Assembly::_GC2RGC(const torch::Tensor &p_GC) const
    {
        std::vector<torch::Tensor> RGC;
        for (size_t i = 0; i < this->m_RGC_remain_index.size(); ++i)
        {
            RGC.push_back(torch::zeros(this->m_RGC_size[i], this->m_device));
            RGC.back().index_put_(
                {this->m_RGC_remain_index[i]},
                p_GC.slice(0, this->m_GC_list_indexStart[i], this->m_GC_list_indexStart[i + 1]));
        }
        for (const auto &c : this->m_constraints_forward)
        {
            RGC = c->modify_RGC(RGC);
        }
        for (const auto &b : this->m_boundarys_enabled)
        {
            RGC = b->modify_RGC(RGC);
        }
        return RGC;
    }
    torch::Tensor Assembly::_RGC2GC(const std::vector<torch::Tensor> &p_RGC) const
    {
        std::vector<torch::Tensor> values;
        for (size_t i = 0; i < p_RGC.size(); ++i)
        {
            values.push_back(p_RGC[i].index({this->m_RGC_remain_index[i]}).flatten());
        }
        const auto GC = torch::cat(values, 0);
        return GC;
    }
    std::vector<torch::Tensor> Assembly::refine_RGC(const std::vector<torch::Tensor> &p_RGC) const
    {
        std::vector<torch::Tensor> RGC_out;
        for (const auto &value : p_RGC)
        {
            RGC_out.push_back(value.clone().detach());
        }
        for (const auto &instance : this->m_instances | std::views::values)
        {
            RGC_out = instance->refine_RGC(RGC_out);
        }
        return RGC_out;
    }
    torch::Tensor Assembly::assemble_force(std::optional<std::vector<torch::Tensor>> p_RGC,
                                           const torch::Tensor &p_GC) const
    {
        if (!p_RGC)
        {
            if (!p_GC.defined())
            {
                throw std::invalid_argument("Either RGC or GC must be provided.");
            }
            p_RGC = this->_GC2RGC(p_GC);
        }
        c10::IValue R_values(c10::List<torch::Tensor>{});
        c10::IValue R_indices(c10::List<torch::Tensor>{});
        for (const auto &ins : this->m_instances_enabled)
        {
            const auto response = ins->structural_stiffness(*p_RGC, true);
            const auto &Ra_indice = response.at(0);
            const auto &Ra_values = response.at(1);
            R_values.toTensorList().push_back(Ra_values);
            R_indices.toTensorList().push_back(Ra_indice);
        }
        std::vector<torch::Tensor> ff;
        for (const auto &f : this->m_loads_enabled)
        {
            const auto response = f->get_stiffness(*p_RGC, true);
            const auto &Rf_indice = response.at(0);
            const auto &Rf_values = response.at(1);
            R_values.toTensorList().push_back(-Rf_values);
            R_indices.toTensorList().push_back(Rf_indice);
            ff.push_back(torch::zeros({this->m_RGC_list_indexStart.back()}, this->m_device)
                             .scatter_add_(0, Rf_indice.to(torch::kLong), Rf_values));
        }
        R_indices = torch::cat(R_indices.toTensorVector(), 0);
        R_values = torch::cat(R_values.toTensorVector(), 0);
        auto R0 = torch::zeros({this->m_RGC_list_indexStart.back()}, this->m_device);
        R0.scatter_add_(0, R_indices.toTensor().to(torch::kLong), R_values.toTensor());
        auto R = R0;
        for (const auto &c : this->m_constraints_backward)
        {
            const auto R_new = c->modify_R_K(*p_RGC, R, {}, {}, true).at(0);
            R = R + R_new;
        }
        R = R.index({this->m_RGC_remain_index_flatten});
        return R;
    }
    std::array<torch::Tensor, 3> Assembly::_assemble_generalized_Matrix(
        std::optional<std::vector<torch::Tensor>> p_RGC, const torch::Tensor &p_GC) const
    {
        if (!p_RGC)
        {
            if (!p_GC.defined())
            {
                throw std::invalid_argument("Either RGC or GC must be provided.");
            }
            p_RGC = this->_GC2RGC(p_GC);
        }
        c10::IValue K_values(c10::List<torch::Tensor>{});
        c10::IValue K_indices(c10::List<torch::Tensor>{});
        c10::IValue R_values(c10::List<torch::Tensor>{});
        c10::IValue R_indices(c10::List<torch::Tensor>{});
        for (const auto &ins : this->m_instances_enabled)
        {
            const auto response = ins->structural_stiffness(*p_RGC);
            const auto &Ra_indice = response.at(0);
            const auto &Ra_values = response.at(1);
            const auto &Ka_indice = response.at(2);
            const auto &Ka_value = response.at(3);
            K_values.toTensorList().push_back(Ka_value);
            K_indices.toTensorList().push_back(Ka_indice);
            R_values.toTensorList().push_back(Ra_values);
            R_indices.toTensorList().push_back(Ra_indice);
        }
        std::vector<torch::Tensor> ff;
        for (const auto &f : this->m_loads_enabled)
        {
            const auto response = f->get_stiffness(*p_RGC);
            const auto &Rf_indice = response.at(0);
            const auto &Rf_values = response.at(1);
            const auto &Kf_indice = response.at(2);
            const auto &Kf_value = response.at(3);
            K_values.toTensorList().push_back(-Kf_value);
            K_indices.toTensorList().push_back(Kf_indice);
            R_values.toTensorList().push_back(-Rf_values);
            R_indices.toTensorList().push_back(Rf_indice);
            ff.push_back(torch::zeros({this->m_RGC_list_indexStart.back()}, this->m_device)
                             .scatter_add_(0, Rf_indice.to(torch::kLong), Rf_values));
        }
        K_indices = torch::cat(K_indices.toTensorVector(), 1);
        K_values = torch::cat(K_values.toTensorVector(), 0);
        R_indices = torch::cat(R_indices.toTensorVector(), 0);
        R_values = torch::cat(R_values.toTensorVector(), 0);
        auto R0 = torch::zeros({this->m_RGC_list_indexStart.back()}, this->m_device);
        R0.scatter_add_(0, R_indices.toTensor().to(torch::kLong), R_values.toTensor());
        return {R0, K_indices.toTensor(), K_values.toTensor()};
    }
    std::array<torch::Tensor, 3> Assembly::assemble_Stiffness_Matrix(
        std::optional<std::vector<torch::Tensor>> p_RGC, const torch::Tensor &p_GC) const
    {
        if (!p_RGC)
        {
            if (!p_GC.defined())
            {
                throw std::invalid_argument("Either RGC or GC must be provided.");
            }
            p_RGC = this->_GC2RGC(p_GC);
        }
        auto [R0, K_indices, K_values] = this->_assemble_generalized_Matrix(p_RGC);
        auto [R, reduced_indices, reduced_values] =
            this->_assemble_reduced_Matrix(*p_RGC, R0, K_indices, K_values);
        return {R, reduced_indices, reduced_values};
    }
    std::array<torch::Tensor, 3> Assembly::_assemble_reduced_Matrix(const std::vector<torch::Tensor> &p_RGC,
                                                                    const torch::Tensor &p_R0,
                                                                    torch::Tensor p_K_indices,
                                                                    torch::Tensor p_K_values) const
    {
        auto R = p_R0;
        for (const auto &c : this->m_constraints_backward)
        {
            const auto response = c->modify_R_K(p_RGC, R, p_K_indices, p_K_values);
            const auto &R_new = response.at(0);
            const auto &Kc_indices = response.at(1);
            const auto &Kc_values = response.at(2);
            p_K_indices = torch::cat({p_K_indices, Kc_indices}, 1);
            p_K_values = torch::cat({p_K_values, Kc_values});
            R = R + R_new;
        }
        const auto index_remain = this->m_RGC_remain_index_flatten.index({p_K_indices[0].cpu()}) &
                                  this->m_RGC_remain_index_flatten.index({p_K_indices[1].cpu()});
        p_K_values = p_K_values.index({index_remain});
        p_K_indices = p_K_indices.index({Slice(), index_remain});
        p_K_indices[0] = std::get<1>(torch::_unique(p_K_indices[0], true, true));
        p_K_indices[1] = std::get<1>(torch::_unique(p_K_indices[1], true, true));
        R = R.index({this->m_RGC_remain_index_flatten});
        return {R, p_K_indices, p_K_values};
    }
    torch::Tensor Assembly::_total_Potential_Energy(std::optional<std::vector<torch::Tensor>> p_RGC,
                                                    const torch::Tensor &p_GC) const
    {
        if (!p_RGC)
        {
            if (!p_GC.defined())
            {
                throw std::invalid_argument("Either RGC or GC must be provided.");
            }
            p_RGC = this->_GC2RGC(p_GC);
        }
        auto energy = torch::scalar_tensor(0, this->m_device);
        for (const auto &ins : this->m_instances_enabled)
        {
            energy = energy + ins->potential_energy(*p_RGC);
        }
        for (const auto &f : this->m_loads_enabled)
        {
            energy = energy - f->get_potential_energy(*p_RGC);
        }
        return energy;
    }
    void Assembly::add_part(std::shared_ptr<Part> p_part, std::optional<std::string> p_name)
    {
        TORCH_CHECK(p_part);
        if (!p_name)
        {
            const std::string name = "Part";
            auto number = this->m_parts.size();
            while (this->m_parts.contains(name + "-" + std::to_string(number)))
            {
                ++number;
            }
            p_name = name + "-" + std::to_string(number);
        }
        if (this->m_parts.contains(*p_name))
        {
            throw std::invalid_argument("Part with name " + *p_name + " already exists in the assembly.");
        }
        this->m_parts.insert_or_assign(*p_name, std::move(p_part));
    }
    std::shared_ptr<Part> Assembly::get_part(const std::string &p_name) const
    {
        if (!this->m_parts.contains(p_name))
        {
            throw std::invalid_argument("Part with name " + p_name + " does not exist in the assembly.");
        }
        return this->m_parts.at(p_name);
    }
    void Assembly::delete_part(const std::string &p_name)
    {
        if (this->m_parts.contains(p_name))
        {
            this->m_parts.erase(p_name);
        }
        else
        {
            throw std::invalid_argument("Part with name " + p_name + " does not exist in the assembly.");
        }
    }
    void Assembly::add_instance(std::shared_ptr<Instance> p_instance, std::optional<std::string> p_name)
    {
        TORCH_CHECK(p_instance);
        if (!p_name)
        {
            const std::string name = std::string(p_instance->class_name());
            auto number = this->m_instances.size();
            while (this->m_instances.contains(name + "-" + std::to_string(number)))
            {
                ++number;
            }
            p_name = name + "-" + std::to_string(number);
        }
        if (this->m_instances.contains(*p_name))
        {
            throw std::invalid_argument("Instance with name " + *p_name + " already exists in the assembly.");
        }
        if (this->m_parts.contains(p_instance->m_part_name))
        {
            p_instance->m_part = this->m_parts.at(p_instance->m_part_name);
        }
        this->m_instances.insert_or_assign(*p_name, std::move(p_instance));
    }
    std::shared_ptr<Instance> Assembly::get_instance(const std::string &p_name) const
    {
        if (!this->m_instances.contains(p_name))
        {
            throw std::invalid_argument("Instance with name " + p_name + " does not exist in the assembly.");
        }
        return this->m_instances.at(p_name);
    }
    void Assembly::delete_instance(const std::string &p_name)
    {
        if (this->m_instances.contains(p_name))
        {
            this->m_instances.erase(p_name);
        }
        else
        {
            throw std::invalid_argument("Instance with name " + p_name + " does not exist in the assembly.");
        }
    }
    std::string Assembly::add_reference_point(std::shared_ptr<ReferencePoint> p_rp,
                                              std::optional<std::string> p_name)
    {
        TORCH_CHECK(p_rp);
        if (!p_name)
        {
            const std::string name = "rp";
            auto number = this->m_reference_points.size();
            while (this->m_reference_points.contains(name + "-" + std::to_string(number)))
            {
                ++number;
            }
            p_name = name + "-" + std::to_string(number);
        }
        this->m_reference_points.insert_or_assign(*p_name, std::move(p_rp));
        return *p_name;
    }
    std::shared_ptr<ReferencePoint> Assembly::get_reference_point(const std::string &p_name) const
    {
        if (!this->m_reference_points.contains(p_name))
        {
            throw std::invalid_argument("Reference point '" + p_name + "' not found in the model.");
        }
        return this->m_reference_points.at(p_name);
    }
    void Assembly::delete_reference_point(const std::string &p_name)
    {
        if (this->m_reference_points.contains(p_name))
        {
            this->m_reference_points.erase(p_name);
        }
        else
        {
            throw std::invalid_argument("Reference point '" + p_name + "' not found in the model.");
        }
    }
    std::string Assembly::add_load(std::shared_ptr<BaseLoad> p_load, std::optional<std::string> p_name)
    {
        TORCH_CHECK(p_load);
        if (!p_name)
        {
            const std::string name = std::string(p_load->class_name());
            auto number = this->m_loads.size();
            while (this->m_loads.contains(name + "-" + std::to_string(number)))
            {
                ++number;
            }
            p_name = name + "-" + std::to_string(number);
        }
        this->m_loads.insert_or_assign(*p_name, std::move(p_load));
        return *p_name;
    }
    std::shared_ptr<BaseLoad> Assembly::get_load(const std::string &p_name) const
    {
        if (!this->m_loads.contains(p_name))
        {
            throw std::invalid_argument("Load '" + p_name + "' not found in the model.");
        }
        return this->m_loads.at(p_name);
    }
    void Assembly::delete_load(const std::string &p_name)
    {
        if (this->m_loads.contains(p_name))
        {
            this->m_loads.erase(p_name);
        }
        else
        {
            throw std::invalid_argument("Load '" + p_name + "' not found in the model.");
        }
    }
    std::string Assembly::add_constraint(std::shared_ptr<BaseConstraint> p_constraint,
                                         std::optional<std::string> p_name)
    {
        TORCH_CHECK(p_constraint);
        if (!p_name)
        {
            const std::string name = std::string(p_constraint->class_name());
            auto number = this->m_constraints.size();
            while (this->m_constraints.contains(name + "-" + std::to_string(number)))
            {
                ++number;
            }
            p_name = name + "-" + std::to_string(number);
        }
        this->m_constraints.insert_or_assign(*p_name, std::move(p_constraint));
        return *p_name;
    }
    std::shared_ptr<BaseConstraint> Assembly::get_constraint(const std::string &p_name) const
    {
        if (!this->m_constraints.contains(p_name))
        {
            throw std::invalid_argument("Constraint '" + p_name + "' not found in the model.");
        }
        return this->m_constraints.at(p_name);
    }
    void Assembly::delete_constraint(const std::string &p_name)
    {
        if (this->m_constraints.contains(p_name))
        {
            this->m_constraints.erase(p_name);
        }
        else
        {
            throw std::invalid_argument("Constraint '" + p_name + "' not found in the model.");
        }
    }
    std::string Assembly::add_boundary(std::shared_ptr<BaseBoundary> p_boundary,
                                       std::optional<std::string> p_name)
    {
        TORCH_CHECK(p_boundary);
        if (!p_name)
        {
            const std::string name = std::string(p_boundary->class_name());
            auto number = this->m_boundarys.size();
            while (this->m_boundarys.contains(name + "-" + std::to_string(number)))
            {
                ++number;
            }
            p_name = name + "-" + std::to_string(number);
        }
        this->m_boundarys.insert_or_assign(*p_name, std::move(p_boundary));
        return *p_name;
    }
    std::shared_ptr<BaseBoundary> Assembly::get_boundary(const std::string &p_name) const
    {
        if (!this->m_boundarys.contains(p_name))
        {
            throw std::invalid_argument("Boundary '" + p_name + "' not found in the model.");
        }
        return this->m_boundarys.at(p_name);
    }
    void Assembly::delete_boundary(const std::string &p_name)
    {
        if (this->m_boundarys.contains(p_name))
        {
            this->m_boundarys.erase(p_name);
        }
        else
        {
            throw std::invalid_argument("Boundary '" + p_name + "' not found in the model.");
        }
    }
    void Assembly::add_loads(const std::map<std::string, std::shared_ptr<BaseLoad>> &p_loads_dict)
    {
        for (const auto &item : p_loads_dict)
        {
            this->add_load(item.second, item.first);
        }
    }
    void Assembly::delete_all_loads()
    {
        this->m_loads.clear();
    }
    std::shared_ptr<BaseObj> Assembly::get_object(const std::string &p_name,
                                                  const std::string &p_obj_type) const
    {
        std::vector<std::pair<std::string, std::shared_ptr<BaseObj>>> found;
        bool valid = p_obj_type == "auto";
        if (p_obj_type == "auto" || p_obj_type == "instance")
        {
            valid = true;
            if (this->m_instances.contains(p_name))
            {
                found.emplace_back("instance", this->m_instances.at(p_name));
            }
        }
        if (p_obj_type == "auto" || p_obj_type == "rp")
        {
            valid = true;
            if (this->m_reference_points.contains(p_name))
            {
                found.emplace_back("rp", this->m_reference_points.at(p_name));
            }
        }
        if (p_obj_type == "auto" || p_obj_type == "load")
        {
            valid = true;
            if (this->m_loads.contains(p_name))
            {
                found.emplace_back("load", this->m_loads.at(p_name));
            }
        }
        if (p_obj_type == "auto" || p_obj_type == "constraint")
        {
            valid = true;
            if (this->m_constraints.contains(p_name))
            {
                found.emplace_back("constraint", this->m_constraints.at(p_name));
            }
        }
        if (p_obj_type == "auto" || p_obj_type == "boundary")
        {
            valid = true;
            if (this->m_boundarys.contains(p_name))
            {
                found.emplace_back("boundary", this->m_boundarys.at(p_name));
            }
        }
        if (!valid)
        {
            throw std::invalid_argument("Unknown object type: " + p_obj_type);
        }
        if (found.empty())
        {
            throw std::invalid_argument("Object '" + p_name + "' not found.");
        }
        if (found.size() > 1)
        {
            throw std::invalid_argument("Object name '" + p_name +
                                        "' is ambiguous. Please set obj_type explicitly.");
        }
        return found[0].second;
    }
    WorkCondition Assembly::get_work_conditions() const
    {
        WorkCondition workcondition;
        for (const auto &load : this->m_loads)
        {
            workcondition.m_load_info.emplace(load.first, load.second->m_parameters);
        }
        for (const auto &item : this->m_instances)
        {
            workcondition.m_ins_enabled.emplace(item.first, item.second->m_enabled);
        }
        for (const auto &item : this->m_loads)
        {
            workcondition.m_load_enabled.emplace(item.first, item.second->m_enabled);
        }
        for (const auto &item : this->m_constraints)
        {
            workcondition.m_constraint_enabled.emplace(item.first, item.second->m_enabled);
        }
        for (const auto &item : this->m_boundarys)
        {
            workcondition.m_boundary_enabled.emplace(item.first, item.second->m_enabled);
        }
        return workcondition;
    }
    void Assembly::set_work_conditions(const WorkCondition &p_workcondition)
    {
        const auto &load_info = p_workcondition.m_load_info;
        for (const auto &item : load_info)
        {
            const auto &name = item.first;
            if (this->m_loads.contains(name))
            {
                this->m_loads.at(name)->m_parameters = item.second;
            }
            else
            {
                std::cerr << "Warning: Load '" << name
                          << "' not found in the model. Skipping parameter update.\n";
            }
        }
        for (const auto &item : p_workcondition.m_ins_enabled)
        {
            const auto &name = item.first;
            if (this->m_instances.contains(name))
            {
                this->m_instances.at(name)->m_enabled = item.second;
            }
            else
            {
                std::cerr << "Warning: Instance '" << name
                          << "' not found in the model. Skipping parameter update.\n";
            }
        }
        for (const auto &item : p_workcondition.m_load_enabled)
        {
            const auto &name = item.first;
            if (this->m_loads.contains(name))
            {
                this->m_loads.at(name)->m_enabled = item.second;
            }
            else
            {
                std::cerr << "Warning: Load '" << name
                          << "' not found in the model. Skipping parameter update.\n";
            }
        }
        for (const auto &item : p_workcondition.m_constraint_enabled)
        {
            const auto &name = item.first;
            if (this->m_constraints.contains(name))
            {
                this->m_constraints.at(name)->m_enabled = item.second;
            }
            else
            {
                std::cerr << "Warning: Constraint '" << name
                          << "' not found in the model. Skipping parameter update.\n";
            }
        }
        for (const auto &item : p_workcondition.m_boundary_enabled)
        {
            const auto &name = item.first;
            if (this->m_boundarys.contains(name))
            {
                this->m_boundarys.at(name)->m_enabled = item.second;
            }
            else
            {
                std::cerr << "Warning: Boundary '" << name
                          << "' not found in the model. Skipping parameter update.\n";
            }
        }
        this->define_required_DoFs();
    }
    void Assembly::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        this->Serializable::detach_tensor_attributes(p_graph);
        p_graph.detach(this->m_parts);
        p_graph.detach(this->m_instances);
        p_graph.detach(this->m_reference_points);
        p_graph.detach(this->m_loads);
        p_graph.detach(this->m_constraints);
        p_graph.detach(this->m_boundarys);
        p_graph.detach(this->m_instances_enabled);
        p_graph.detach(this->m_loads_enabled);
        p_graph.detach(this->m_constraints_forward);
        p_graph.detach(this->m_constraints_backward);
        p_graph.detach(this->m_boundarys_enabled);
        p_graph.detach(this->m_RGC);
        p_graph.detach_numpy(this->m_RGC_remain_index);
        p_graph.detach(this->m_RGC_remain_index_flatten);
        p_graph.detach(this->m_GC);
    }
} // namespace torchfea
