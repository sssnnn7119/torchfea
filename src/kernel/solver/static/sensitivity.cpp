#include "solver/static/solver.h"

#include "detail/tensor_graph.h"

#include <c10/util/ScopeExit.h>
#include <torch/autograd.h>

#include <map>

namespace torchfea
{
    namespace
    {
        /// Matches torch.autograd.functional.jvp with create_graph=False (two VJPs).
        torch::Tensor jvp(const std::function<torch::Tensor(const torch::Tensor &)> &p_func,
                          const torch::Tensor &p_input, const torch::Tensor &p_v)
        {
            torch::AutoGradMode enable_grad(true);
            const auto input = p_input.detach().requires_grad_(true);
            const auto output = p_func(input);
            if (!output.requires_grad())
            {
                return torch::zeros_like(output);
            }
            const auto cotangent = torch::zeros_like(output).requires_grad_(true);
            const auto grad = torch::autograd::grad({output}, {input}, {cotangent}, true, true, true).at(0);
            if (!grad.defined() || !grad.requires_grad())
            {
                return torch::zeros_like(output);
            }
            const auto col = torch::autograd::grad({grad}, {cotangent}, {p_v}, false, false, true).at(0);
            return col.defined() ? col.detach() : torch::zeros_like(output);
        }
    } // namespace
    std::map<std::string, torch::Tensor> StaticImplicitSolver::get_jacobian(
        StaticResult &p_result, std::optional<std::vector<std::string>> p_load_names)
    {
        this->m_assembly->set_work_conditions(p_result.m_work_conditions.value());
        if (!p_load_names)
        {
            p_load_names.emplace();
            for (const auto &[name, load] : this->m_assembly->m_loads)
            {
                p_load_names->push_back(name);
            }
        }
        std::vector<torch::Tensor> total_params_list;
        for (const auto &load_name : *p_load_names)
        {
            const auto load = this->m_assembly->m_loads.at(load_name);
            total_params_list.push_back(load->m_parameters.flatten());
        }
        const auto total_params = torch::cat(total_params_list, 0);
        const auto closure_R = [&](const torch::Tensor &p_total_params) {
            int64_t index_now = 0;
            for (const auto &load_name : *p_load_names)
            {
                const auto load = this->m_assembly->m_loads.at(load_name);
                const auto param_len = load->m_parameters.numel();
                load->m_parameters = p_total_params.slice(0, index_now, index_now + param_len)
                                         .reshape(load->m_parameters.sizes());
                index_now += param_len;
            }
            const auto R = this->m_assembly->assemble_force({}, p_result.m_GC.to(this->m_assembly->m_device));
            for (const auto &load_name : *p_load_names)
            {
                const auto load = this->m_assembly->m_loads.at(load_name);
                load->m_parameters = load->m_parameters.detach();
            }
            return R;
        };
        const auto num_params = total_params.numel();
        torch::Tensor Rdp;
        if (num_params > 0)
        {
            std::vector<torch::Tensor> Rdp_cols;
            for (int64_t i = 0; i < num_params; ++i)
            {
                auto basis_vector_now = torch::zeros_like(total_params);
                basis_vector_now[i] = 1.;
                const auto col = jvp(closure_R, total_params, basis_vector_now);
                Rdp_cols.push_back(col);
            }
            Rdp = torch::stack(Rdp_cols, 1);
        }
        else
        {
            const auto R_dummy = closure_R(total_params);
            Rdp = torch::zeros({R_dummy.size(0), 0}, total_params.options());
        }
        if (!p_result.m_if_factorized)
        {
            p_result.factorize_stiffness_matrix(*this->m_assembly);
        }
        const auto jacobian = -p_result.m_K_solver->solve(Rdp);
        std::map<std::string, torch::Tensor> jacobian_output;
        int64_t index_now = 0;
        for (const auto &load_name : *p_load_names)
        {
            const auto load = this->m_assembly->m_loads.at(load_name);
            const auto param_len = load->m_parameters.numel();
            jacobian_output.insert_or_assign(
                load_name, jacobian.slice(1, index_now, index_now + param_len).to(p_result.m_GC));
            index_now += param_len;
        }
        return jacobian_output;
    }
    template <class T> void StaticImplicitSolver::_detach_recursive(T &p_obj)
    {
        detail::TensorGraph visited;
        visited.detach(p_obj);
    }
    torch::Tensor StaticImplicitSolver::get_sensitivity(
        StaticResult &p_fe_result, const torch::Tensor &p_design_vars,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_func,
        const std::function<torch::Tensor(StaticResult &, Assembly &)> &p_compute_objective_func)
    {
        torch::Tensor design_vars_grad;
        const auto cleanup = [&] {
            this->_detach_recursive(*this->m_assembly);
            this->_detach_recursive(p_fe_result);
            p_fe_result.remove_stored_factorization();
        };
        try
        {
            this->m_assembly->set_work_conditions(p_fe_result.m_work_conditions.value());
            if (!p_fe_result.m_if_factorized)
            {
                p_fe_result.factorize_stiffness_matrix(*this->m_assembly);
            }
            design_vars_grad = p_design_vars.clone().detach().requires_grad_(true);
            const auto GC_grad = p_fe_result.m_GC.clone().detach().requires_grad_(true);
            p_fe_result.m_GC = GC_grad;
            p_apply_func(*this->m_assembly, design_vars_grad);
            this->m_assembly->initialize();
            const auto objective = p_compute_objective_func(p_fe_result, *this->m_assembly);
            objective.backward({}, true);
            if (!GC_grad.grad().defined())
            {
                throw std::runtime_error("Objective function must depend on the displacement GC.");
            }
            const auto LdU = GC_grad.grad().clone().detach();
            const auto W_tensor = p_fe_result.m_K_solver->solve(-LdU);
            const auto R = this->m_assembly->assemble_force({}, p_fe_result.m_GC);
            const auto work = torch::dot(W_tensor, R);
            work.backward();
            if (!design_vars_grad.grad().defined())
            {
                const auto result = torch::zeros_like(p_design_vars);
                cleanup();
                return result;
            }
        }
        catch (...)
        {
            cleanup();
            throw;
        }
        cleanup();
        return design_vars_grad.grad().clone().detach();
    }
    torch::Tensor StaticImplicitSolver::get_jacobian_sensitivity(
        StaticResult &p_fe_result, const torch::Tensor &p_design_vars,
        const std::vector<std::string> &p_load_names,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_func,
        const std::function<torch::Tensor(StaticResult &, Assembly &)> &p_compute_objective_func)
    {
        const auto objfuncs = [&](const std::vector<std::reference_wrapper<StaticResult>> &p_fe_results,
                                  Assembly &p_assembly) {
            return p_compute_objective_func(p_fe_results.at(0), p_assembly);
        };
        return this->get_jacobian_sensitivity_multistep({p_fe_result}, p_design_vars, p_load_names,
                                                        p_apply_func, objfuncs);
    }
    torch::Tensor StaticImplicitSolver::get_jacobian_sensitivity_multistep(
        const std::vector<std::reference_wrapper<StaticResult>> &p_fe_results,
        const torch::Tensor &p_design_vars, const std::vector<std::string> &p_load_names,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_func,
        const std::function<torch::Tensor(const std::vector<std::reference_wrapper<StaticResult>> &,
                                          Assembly &)> &p_compute_objective_funcs)
    {
        if (p_fe_results.empty())
        {
            throw std::invalid_argument("Jacobian sensitivity requires at least one equilibrium state.");
        }
        std::vector<WorkCondition> saved_conditions;
        for (const auto &state : p_fe_results)
        {
            saved_conditions.push_back(state.get().m_work_conditions.value());
        }
        // Rebind the original tensor handles on every exit. Factorization and load-Jacobian
        // evaluation use the result's work condition, so the differentiable bindings are local to this call.
        size_t active_state = 0;
        const auto restore_conditions = c10::make_scope_exit([&] {
            for (size_t i = 0; i < p_fe_results.size(); ++i)
            {
                std::swap(p_fe_results[i].get().m_work_conditions.value(), saved_conditions[i]);
            }
            for (const auto &[name, parameters] : p_fe_results[active_state].get().m_work_conditions.value().m_load_info)
            {
                const auto load = this->m_assembly->m_loads.find(name);
                if (load != this->m_assembly->m_loads.end())
                {
                    load->second->m_parameters = parameters;
                }
            }
        });
        torch::Tensor sensitivity;
        try
        {
            const auto design_vars_grad = p_design_vars.clone().detach().requires_grad_(true);
            bool design_updates_loads = false;
            for (size_t idx = 0; idx < p_fe_results.size(); ++idx)
            {
                active_state = idx;
                auto &fe_result = p_fe_results[idx].get();
                if (idx == 0 || design_updates_loads)
                {
                    // A callback may assign a new tensor or update a parameter through a view.
                    // Clone before invoking it so neither operation edits the saved equilibrium state.
                    auto condition = saved_conditions[idx];
                    std::map<std::string, int64_t> versions;
                    for (auto &[name, parameters] : condition.m_load_info)
                    {
                        parameters = parameters.clone();
                        versions.emplace(name, parameters._version());
                    }
                    this->m_assembly->set_work_conditions(condition);
                    p_apply_func(*this->m_assembly, design_vars_grad);
                    fe_result.m_work_conditions = this->m_assembly->get_work_conditions();
                    if (idx == 0)
                    {
                        // Geometry- and material-only design mappings still run once. A load
                        // mapping must see each state's own parameter values before differentiation.
                        for (const auto &[name, parameters] : fe_result.m_work_conditions.value().m_load_info)
                        {
                            const auto original = condition.m_load_info.find(name);
                            if (original == condition.m_load_info.end() ||
                                !parameters.is_same(original->second) ||
                                parameters._version() != versions.at(name))
                            {
                                design_updates_loads = true;
                                break;
                            }
                        }
                    }
                    this->m_assembly->initialize();
                }
                this->m_assembly->set_work_conditions(fe_result.m_work_conditions.value());
                if (!fe_result.m_if_factorized)
                {
                    fe_result.factorize_stiffness_matrix(*this->m_assembly);
                }
                const auto jacobian_dict =
                    std::all_of(p_load_names.begin(), p_load_names.end(),
                                [&](const auto &p_name) { return fe_result.m_jacobian.contains(p_name); })
                        ? fe_result.m_jacobian
                        : this->get_jacobian(fe_result, p_load_names);
                const auto GC_grad = fe_result.m_GC.clone().detach().requires_grad_(true);
                std::map<std::string, torch::Tensor> jacobian_grad;
                for (const auto &item : jacobian_dict)
                {
                    jacobian_grad.emplace(item.first, item.second.detach().clone().requires_grad_(true));
                }
                fe_result.m_GC = GC_grad;
                fe_result.m_jacobian = jacobian_grad;
            }
            // A missing Jacobian is computed with temporary load parameters. The objective
            // must see the design-bound parameters of the last state as well as its Jacobian.
            this->m_assembly->set_work_conditions(p_fe_results.back().get().m_work_conditions.value());
            const auto objective = p_compute_objective_funcs(p_fe_results, *this->m_assembly);
            objective.backward({}, true);
            for (size_t idx = 0; idx < p_fe_results.size(); ++idx)
            {
                active_state = idx;
                auto &fe_result = p_fe_results[idx].get();
                this->m_assembly->set_work_conditions(fe_result.m_work_conditions.value());
                const auto R_grad = this->m_assembly->assemble_force({}, fe_result.m_GC);
                torch::Tensor jacobian;
                if (!p_load_names.empty())
                {
                    std::vector<torch::Tensor> columns;
                    for (const auto &load_name : p_load_names)
                    {
                        columns.push_back(fe_result.m_jacobian.at(load_name));
                    }
                    jacobian = torch::cat(columns, 1).detach();
                }
                else
                {
                    jacobian = torch::zeros({fe_result.m_GC.numel(), 0}, fe_result.m_GC.options());
                }
                const auto Ldx = fe_result.m_GC.grad().defined() ? fe_result.m_GC.grad().clone().detach()
                                                                 : torch::zeros_like(fe_result.m_GC);
                torch::Tensor Ldy;
                if (!p_load_names.empty())
                {
                    std::map<std::string, torch::Tensor> Ldy_dict;
                    for (const auto &item : fe_result.m_jacobian)
                    {
                        const auto &v = item.second;
                        Ldy_dict.emplace(item.first, v.grad().defined() ? v.grad().clone().detach()
                                                                        : torch::zeros_like(v));
                    }
                    std::vector<torch::Tensor> columns;
                    for (const auto &load_name : p_load_names)
                    {
                        columns.push_back(Ldy_dict.at(load_name));
                    }
                    Ldy = torch::cat(columns, 1).detach();
                }
                else
                {
                    Ldy = torch::zeros({fe_result.m_GC.numel(), 0}, fe_result.m_GC.options());
                }
                const auto W0_tensor = -fe_result.m_K_solver->solve(Ldx);
                std::vector<torch::Tensor> total_load_params_list;
                for (const auto &load_name : p_load_names)
                {
                    const auto load = this->m_assembly->m_loads.at(load_name);
                    total_load_params_list.push_back(load->m_parameters.flatten());
                }
                const auto total_load_params = total_load_params_list.empty()
                                                   ? torch::zeros({0}, fe_result.m_GC.options())
                                                   : torch::cat(total_load_params_list, 0);
                const auto num_load_params = total_load_params.numel();
                auto obj_part_y = torch::zeros({1}, fe_result.m_GC.options());
                const auto K_indices = this->m_assembly->assemble_Stiffness_Matrix({}, fe_result.m_GC)[1];
                auto wKdp = torch::zeros_like(fe_result.m_GC);
                for (int64_t para_idx = 0; para_idx < num_load_params; ++para_idx)
                {
                    const auto Ldy_now = Ldy.select(1, para_idx);
                    if (!Ldy_now.any().item<bool>())
                    {
                        continue;
                    }
                    const auto W1_tensor = fe_result.m_K_solver->solve(Ldy_now).to(fe_result.m_GC);
                    // Each derivative probes one load coordinate. Earlier columns and R_grad
                    // must retain the parameter values saved on their own autograd graphs.
                    const auto with_load_now = [&](const torch::Tensor &p_load_now, const auto &p_evaluate) {
                        int64_t index_now = 0;
                        for (const auto &load_name : p_load_names)
                        {
                            const auto load = this->m_assembly->m_loads.at(load_name);
                            const auto param_len = load->m_parameters.numel();
                            const auto idx_now = para_idx - index_now;
                            if (0 <= idx_now && idx_now < param_len)
                            {
                                const auto original = load->m_parameters;
                                auto parameters = original.clone();
                                // The independent perturbation is zero at the current design.
                                // Preserve its design dependence in mixed derivatives.
                                parameters.index_put_({idx_now},
                                                      original[idx_now] + (p_load_now - p_load_now.detach()));
                                const auto restore =
                                    c10::make_scope_exit([&] { load->m_parameters = original; });
                                load->m_parameters = std::move(parameters);
                                return p_evaluate();
                            }
                            index_now += param_len;
                        }
                        throw std::out_of_range("Load Jacobian column outside the parameter vector");
                    };
                    const auto get_Kdp = [&](const torch::Tensor &p_load_now) {
                        const auto GC_now = fe_result.m_GC + jacobian.select(1, para_idx).detach() *
                                                                 (p_load_now - p_load_now.detach());
                        return with_load_now(p_load_now, [&] {
                            return this->m_assembly->assemble_Stiffness_Matrix({}, GC_now)[2];
                        });
                    };
                    const auto Kdp_values = jvp(get_Kdp, total_load_params.slice(0, para_idx, para_idx + 1),
                                                torch::ones({1}, total_load_params.device()));
                    const auto Kdp =
                        torch::sparse_coo_tensor(K_indices, Kdp_values, fe_result.m_K_sp.sizes());
                    wKdp += torch::mv(Kdp, W1_tensor);
                    const auto get_Rdp = [&](const torch::Tensor &p_load_now) {
                        const auto GC_now = fe_result.m_GC + jacobian.select(1, para_idx).detach() *
                                                                 (p_load_now - p_load_now.detach());
                        return with_load_now(p_load_now, [&] {
                            const auto R = this->m_assembly->assemble_force({}, GC_now);
                            return (R * W1_tensor).sum();
                        });
                    };
                    const auto input = total_load_params.slice(0, para_idx, para_idx + 1);
                    const auto load_now = input.detach().requires_grad_(true);
                    const auto output = get_Rdp(load_now);
                    torch::Tensor derivative;
                    if (output.requires_grad())
                    {
                        derivative = torch::autograd::grad({output}, {load_now}, {}, true, true, true)[0];
                    }
                    obj_part_y -= derivative.defined() ? derivative : torch::zeros_like(load_now);
                }
                const auto wKdpKinv =
                    wKdp.any().item<bool>() ? fe_result.m_K_solver->solve(wKdp) : torch::zeros_like(wKdp);
                const auto obj_part_x = ((W0_tensor + wKdpKinv) * R_grad).sum();
                const auto obj_total = obj_part_x + obj_part_y;
                if (idx < p_fe_results.size() - 1)
                {
                    obj_total.backward({}, true);
                }
                else
                {
                    obj_total.backward();
                }
                fe_result.remove_stored_factorization();
                this->_detach_recursive(fe_result);
            }
            sensitivity = design_vars_grad.grad().defined() ? design_vars_grad.grad().clone().detach()
                                                          : torch::zeros_like(p_design_vars);
        }
        catch (...)
        {
            for (const auto &state : p_fe_results)
            {
                state.get().remove_stored_factorization();
                this->_detach_recursive(state.get());
            }
            this->_detach_recursive(*this->m_assembly);
            throw;
        }
        this->_detach_recursive(*this->m_assembly);
        return sensitivity;
    }
} // namespace torchfea
