#include "solver/static/sensitivity_analyzer.h"

#include "controller.h"
#include "solver/sparse_solver.h"

#include <c10/core/DeviceGuard.h>
#include <torch/csrc/autograd/autograd.h>

#include <memory>
#include <set>

namespace torchfea
{
    namespace
    {
        /// Applies the design once and builds graph-connected snapshots only for the selected steps.
        std::shared_ptr<Assembly> build_design_assembly(
            const AssemblyDefinition &p_definition, const std::vector<const StaticResult *> &p_steps,
            const torch::Tensor &p_design,
            const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_design)
        {
            const auto assembly = p_definition.create_component();
            assembly->bind_parents();
            p_apply_design(*assembly, p_design);
            std::vector<torch::Device> devices;
            devices.reserve(p_steps.size());
            for (const auto *step : p_steps)
            {
                devices.push_back(step->m_execution_device);
            }
            assembly->build_runtimes(devices);
            return assembly;
        }

        /// Factorize the stiffness matrix at the converged GC of this work condition.
        std::unique_ptr<SparseSolver> factorize_stiffness_matrix(const AssemblyRuntime &p_runtime,
                                                                const torch::Tensor &p_gc)
        {
            const torch::NoGradGuard numeric_phase;
            const auto system = p_runtime.assemble_gc_system(p_gc);
            auto K_solver = std::unique_ptr<SparseSolver>(
                new SparseSolver(SparseSolver::from_coo(system.m_indices, system.m_values, p_gc.numel())));
            if (p_gc.numel())
            {
                K_solver->factorize();
            }
            return K_solver;
        }

        /// Compute torch.autograd.functional.jvp with the i-th basis vector by double backward.
        ///
        /// @param[in] p_output Residual or stiffness values already evaluated on the graph.
        /// @param[in] p_parameters Flat parameters of the current load.
        /// @param[in] p_index Local parameter column within this load.
        /// @return Numeric directional derivative, zero for a disconnected parameter.
        torch::Tensor jvp(const torch::Tensor &p_output, const torch::Tensor &p_parameters, const int64_t p_index)
        {
            if (!p_output.requires_grad())
            {
                return torch::zeros_like(p_output);
            }
            const auto grad_outputs = torch::zeros_like(p_output).requires_grad_(true);
            const auto grad_inputs =
                torch::autograd::grad({p_output}, {p_parameters}, {grad_outputs}, true, true, true).front();
            if (!grad_inputs.defined() || !grad_inputs.requires_grad())
            {
                return torch::zeros_like(p_output);
            }
            // Selecting one entry is the dot product with the corresponding basis vector.
            const auto column = torch::autograd::grad({grad_inputs[p_index]}, {grad_outputs}, {},
                                                       false, false, true).front();
            return column.defined() ? column : torch::zeros_like(p_output);
        }

        /// Bind independent parameter leaves in load order without modifying the work condition.
        std::vector<torch::Tensor> load_parameters(AssemblyRuntime &p_runtime,
                                                   const std::vector<std::string> &p_load_names)
        {
            std::vector<torch::Tensor> total_params_list;
            for (const auto &load_name : p_load_names)
            {
                auto parameters = p_runtime.get_load(load_name).enable_parameter_gradients();
                TORCH_CHECK(parameters.dim() == 1 && parameters.requires_grad(),
                            "Expected differentiable flat parameters for load ", load_name);
                total_params_list.push_back(std::move(parameters));
            }
            return total_params_list;
        }

        /// Compute the load Jacobian for one work condition, reusing its factors when available.
        std::map<std::string, torch::Tensor> compute_jacobian(
            const StaticSensitivityState &p_result, const std::vector<std::string> &p_load_names,
            std::unique_ptr<SparseSolver> &p_K_solver)
        {
            // Get the current load parameters in flattened column order.
            AssemblyRuntime runtime(p_result.m_runtime);
            const auto total_params_list = load_parameters(runtime, p_load_names);
            const auto &GC = p_result.m_gc;
            const auto R = runtime.assemble_gc_force(GC);
            std::vector<torch::Tensor> Rdp_cols;
            for (const auto &parameters : total_params_list)
            {
                for (int64_t i = 0; i < parameters.numel(); ++i)
                {
                    // Compute the Jacobian-vector product for the i-th parameter.
                    Rdp_cols.push_back(jvp(R, parameters, i));
                }
            }
            const auto Rdp = Rdp_cols.empty() ? GC.new_zeros({GC.numel(), 0}) : torch::stack(Rdp_cols, 1);

            // Factorize the system if needed, then solve K * jacobian = -Rdp.
            if (!p_K_solver)
            {
                p_K_solver = factorize_stiffness_matrix(p_result.m_runtime, GC);
            }
            const auto jacobian = -p_K_solver->solve(Rdp);

            // Split the columns by load name.
            std::map<std::string, torch::Tensor> jacobian_output;
            int64_t index_now = 0;
            for (std::size_t i = 0; i < p_load_names.size(); ++i)
            {
                const auto param_len = total_params_list[i].numel();
                jacobian_output.emplace(p_load_names[i], jacobian.narrow(1, index_now, param_len));
                index_now += param_len;
            }
            return jacobian_output;
        }
    } // namespace

    std::map<std::string, std::map<std::string, torch::Tensor>> StaticSensitivityAnalyzer::get_jacobian(
        const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads) const
    {
        const auto steps = this->_get_results(p_steps, p_loads);
        const at::AutoGradMode enable_grad(true);
        std::map<std::string, std::map<std::string, torch::Tensor>> result;
        for (const auto *step : steps)
        {
            // Set the load parameters to the assembly.
            const auto device = step->m_execution_device;
            const c10::DeviceGuard guard(device);
            StaticSensitivityState fe_result{this->m_controller.get_assembly().get_runtime(device),
                                             step->m_gc.detach().to(device).clone(), {}};
            fe_result.m_runtime.apply(nullptr, step->m_work_condition, 1.);

            // If no load names are specified, compute for all loads.
            auto load_names = p_loads;
            if (load_names.empty())
            {
                for (const auto &[name, parameters] : step->m_work_condition.m_load_parameters)
                {
                    load_names.push_back(name);
                }
            }
            auto &blocks = result[step->m_work_condition.m_name];
            if (load_names.empty())
            {
                continue;
            }
            std::unique_ptr<SparseSolver> K_solver;
            const auto jacobian_output = compute_jacobian(fe_result, load_names, K_solver);
            for (const auto &[name, block] : jacobian_output)
            {
                blocks.emplace(name, block.detach().cpu());
            }
        }
        return result;
    }

    torch::Tensor StaticSensitivityAnalyzer::get_sensitivity(
        const std::vector<std::string> &p_steps, const torch::Tensor &p_design,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_design,
        const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective) const
    {
        const auto steps = this->_get_results(p_steps, {});
        TORCH_CHECK(p_design.defined() && p_design.is_floating_point(), "Expected floating design variables.");
        std::map<std::string, std::unique_ptr<SparseSolver>> K_solvers;
        for (const auto *step : steps)
        {
            // 0. Set load parameters.
            const auto device = step->m_execution_device;
            const c10::DeviceGuard guard(device);
            AssemblyRuntime runtime(this->m_controller.get_assembly().get_runtime(device));
            runtime.apply(nullptr, step->m_work_condition, 1.);

            // 1. Factorize the system at the solved configuration.
            K_solvers.emplace(step->m_work_condition.m_name, factorize_stiffness_matrix(runtime, step->m_gc.to(device)));
        }

        // 2. Prepare the autograd graph.
        const at::AutoGradMode enable_grad(true);
        const auto design_vars_grad = p_design.detach().cpu().clone().requires_grad_(true);
        std::vector<torch::Tensor> inputs{design_vars_grad};
        for (const auto *step : steps)
        {
            const auto GC_grad = step->m_gc.detach().to(step->m_execution_device).clone().requires_grad_(true);
            inputs.push_back(GC_grad);
        }

        // 3. Apply design variables and initialize the differentiable assembly.
        const auto assembly = build_design_assembly(this->m_controller.get_assembly().get_definition(),
                                                    steps, design_vars_grad, p_apply_design);
        std::map<std::string, StaticSensitivityState> fe_results;
        for (std::size_t idx = 0; idx < steps.size(); ++idx)
        {
            const auto &step = *steps[idx];
            const auto device = step.m_execution_device;
            const c10::DeviceGuard guard(device);
            const auto &GC_grad = inputs[idx + 1];
            auto &fe_result = fe_results.try_emplace(step.m_work_condition.m_name, assembly->get_runtime(device), GC_grad).first->second;
            fe_result.m_runtime.apply(nullptr, step.m_work_condition, 1.);
        }

        // 4. Compute the objective once for all selected work conditions.
        const auto objective = p_objective(fe_results);
        TORCH_CHECK(objective.defined() && objective.numel() == 1 && objective.is_floating_point(),
                    "Expected one floating scalar objective.");

        // 5. Backward pass 1: d_Obj/d_Vars and d_Obj/d_U.
        TORCH_CHECK(objective.requires_grad(), "Objective function must depend on the displacement GC.");
        torch::autograd::backward({objective}, {}, true, false, inputs);
        bool depends_on_gc = false;
        for (std::size_t idx = 0; idx < steps.size(); ++idx)
        {
            const auto &step = *steps[idx];
            const c10::DeviceGuard guard(step.m_execution_device);
            const auto &fe_result = fe_results.at(step.m_work_condition.m_name);
            const auto &GC_grad = fe_result.m_gc;

            // 6. Adjoint equation solve: K * W = -d_Obj/d_U.
            if (!GC_grad.grad().defined())
            {
                continue;
            }
            depends_on_gc = true;
            const auto LdU = GC_grad.grad().clone().detach();
            const auto W_tensor = K_solvers.at(step.m_work_condition.m_name)->solve(-LdU);

            // 7. Backward pass 2: total sensitivity from W^T * R.
            const auto R = fe_result.m_runtime.assemble_gc_force(GC_grad);
            const auto work = W_tensor.dot(R);
            if (work.requires_grad())
            {
                torch::autograd::backward({work}, {}, idx + 1 < steps.size(), false, {design_vars_grad});
            }
            K_solvers.erase(step.m_work_condition.m_name);
        }
        TORCH_CHECK(depends_on_gc, "Objective function must depend on the displacement GC.");
        return design_vars_grad.grad().defined() ? design_vars_grad.grad().clone().detach()
                                                 : torch::zeros_like(design_vars_grad);
    }

    torch::Tensor StaticSensitivityAnalyzer::get_jacobian_sensitivity(
        const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads,
        const torch::Tensor &p_design,
        const std::function<void(Assembly &, const torch::Tensor &)> &p_apply_design,
        const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective) const
    {
        const auto steps = this->_get_results(p_steps, p_loads);
        TORCH_CHECK(p_design.defined() && p_design.is_floating_point(), "Expected floating design variables.");
        const at::AutoGradMode enable_grad(true);
        const auto design_vars_grad = p_design.detach().cpu().clone().requires_grad_(true);
        const auto assembly = build_design_assembly(this->m_controller.get_assembly().get_definition(),
                                                    steps, design_vars_grad, p_apply_design);

        // 0. Set gradient tracking for each step's GC and Jacobians.
        std::map<std::string, StaticSensitivityState> fe_results;
        std::map<std::string, std::unique_ptr<SparseSolver>> K_solvers;
        std::vector<torch::Tensor> inputs{design_vars_grad};
        for (const auto *step : steps)
        {
            // 0. Set load parameters for this step.
            const auto device = step->m_execution_device;
            const c10::DeviceGuard guard(device);
            auto &fe_result = fe_results.try_emplace(step->m_work_condition.m_name, assembly->get_runtime(device),
                                                     step->m_gc.detach().to(device).clone()).first->second;
            fe_result.m_runtime.apply(nullptr, step->m_work_condition, 1.);

            // 1. Factorize the system once for the Jacobian and adjoint solves.
            auto &K_solver = K_solvers[step->m_work_condition.m_name];
            K_solver = factorize_stiffness_matrix(fe_result.m_runtime, fe_result.m_gc);

            // 2. Prepare the Jacobian.
            if (!p_loads.empty())
            {
                fe_result.m_jacobian = compute_jacobian(fe_result, p_loads, K_solver);
            }

            // 3. Prepare the autograd graph.
            fe_result.m_gc.requires_grad_(true);
            inputs.push_back(fe_result.m_gc);
            for (auto &[name, value] : fe_result.m_jacobian)
            {
                value = value.detach().clone().requires_grad_(true);
                inputs.push_back(value);
            }
        }

        // 4. Compute the objective once for all selected work conditions.
        const auto objective = p_objective(fe_results);
        TORCH_CHECK(objective.defined() && objective.numel() == 1 && objective.is_floating_point(),
                    "Expected one floating scalar objective.");

        // 5. Get Ldx and Ldy for the adjoint solve.
        if (objective.requires_grad())
        {
            torch::autograd::backward({objective}, {}, true, false, inputs);
        }
        for (std::size_t idx = 0; idx < steps.size(); ++idx)
        {
            // Each step has its own load state for assembling R, dR/dp and dK/dp.
            const auto &step = *steps[idx];
            const c10::DeviceGuard guard(step.m_execution_device);
            const auto &fe_result = fe_results.at(step.m_work_condition.m_name);
            auto &K_solver = *K_solvers.at(step.m_work_condition.m_name);
            const auto &GC = fe_result.m_gc;

            // 6. Get R for the current step.
            const auto R_grad = fe_result.m_runtime.assemble_gc_force(GC);
            std::vector<torch::Tensor> jacobian_list;
            for (const auto &name : p_loads)
            {
                jacobian_list.push_back(fe_result.m_jacobian.at(name));
            }
            const auto jacobian = jacobian_list.empty() ? GC.new_zeros({GC.numel(), 0})
                                                         : torch::cat(jacobian_list, 1).detach();

            // 7. Compute Ldx and Ldy for the adjoint solve.
            const auto Ldx = GC.grad().defined() ? GC.grad().clone().detach() : torch::zeros_like(GC);
            std::vector<torch::Tensor> Ldy_list;
            for (const auto &value : jacobian_list)
            {
                Ldy_list.push_back(value.grad().defined() ? value.grad().clone().detach() : torch::zeros_like(value));
            }
            const auto Ldy = Ldy_list.empty() ? GC.new_zeros({GC.numel(), 0}) : torch::cat(Ldy_list, 1);

            // 8. Sensitivity for GC.
            const auto W0_tensor = -K_solver.solve(Ldx);

            // 9. Compute the Jacobian sensitivity for each parameter using the chain rule.
            AssemblyRuntime runtime(fe_result.m_runtime);
            const auto total_load_params_list = load_parameters(runtime, p_loads);
            auto obj_part_y = GC.new_zeros({1});
            auto wKdp = torch::zeros_like(GC);
            int64_t para_idx = 0;
            for (const auto &parameters : total_load_params_list)
            {
                for (int64_t idx_now = 0; idx_now < parameters.numel(); ++idx_now, ++para_idx)
                {
                    const auto Ldy_now = Ldy.select(1, para_idx);
                    if (Ldy_now.abs().sum().item<double>() < 1e-8)
                    {
                        continue;
                    }
                    const auto W1_tensor = K_solver.solve(Ldy_now);

                    // Evaluate the stiffness matrix sensitivity dK/dPara using autograd.
                    // The load already references this leaf. No in-place parameter update is needed.
                    const auto load_now = parameters[idx_now];
                    const auto GC_now = GC + jacobian.select(1, para_idx) * (load_now - load_now.detach());
                    const auto K = runtime.assemble_gc_system(GC_now);
                    const auto Kdp_values = jvp(K.m_values, parameters, idx_now);
                    const auto Kdp = torch::sparse_coo_tensor(K.m_indices, Kdp_values, {GC.numel(), GC.numel()},
                                                              Kdp_values.options().layout(torch::kSparse));
                    wKdp += Kdp.mv(W1_tensor);

                    // Evaluate the residual sensitivity dR/dPara with create_graph=True.
                    const auto R = runtime.assemble_gc_force(GC_now);
                    const auto Rdp = torch::autograd::grad({R.dot(W1_tensor)}, {parameters}, {},
                                                           true, true, true).front();
                    if (Rdp.defined())
                    {
                        obj_part_y = obj_part_y - Rdp[idx_now];
                    }
                }
            }
            const auto wKdpKinv_tensor =
                wKdp.abs().sum().item<double>() > 1e-8 ? K_solver.solve(wKdp) : torch::zeros_like(wKdp);
            const auto obj_part_x = ((W0_tensor + wKdpKinv_tensor) * R_grad).sum();
            const auto obj_total = obj_part_x + obj_part_y;
            if (obj_total.requires_grad())
            {
                torch::autograd::backward({obj_total}, {}, idx + 1 < steps.size(), false, {design_vars_grad});
            }

            // Release this step's factorization. The local assembly owns the shared design graph.
            K_solvers.erase(step.m_work_condition.m_name);
        }
        return design_vars_grad.grad().defined() ? design_vars_grad.grad().clone().detach()
                                                 : torch::zeros_like(design_vars_grad);
    }

    std::vector<const StaticResult *> StaticSensitivityAnalyzer::_get_results(
        const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads) const
    {
        const auto &solver = this->m_controller.get_solver();
        const auto &assembly = this->m_controller.get_assembly();
        TORCH_CHECK(!p_steps.empty(), "Select at least one work condition.");
        TORCH_CHECK(solver.m_assembly.lock().get() == &assembly, "Solve the current assembly before analysis.");
        TORCH_CHECK(std::set<std::string>(p_loads.begin(), p_loads.end()).size() == p_loads.size(),
                    "Duplicate load name.");
        std::set<std::string> selected;
        std::vector<const StaticResult *> steps;
        for (const auto &name : p_steps)
        {
            TORCH_CHECK(selected.insert(name).second, "Duplicate work condition: ", name);
            TORCH_CHECK(solver.m_indices.contains(name), "Unknown work condition: ", name);
            const auto &step = solver.get_result(name);
            TORCH_CHECK(step.m_converged && step.m_gc.defined(), "Unconverged work condition: ", name);
            const auto device = step.m_execution_device;
            TORCH_CHECK(assembly.get_runtime(device).get_revision() == solver.m_revisions.at(device),
                        "Solve the updated geometry before analysis: ", name);
            for (const auto &load : p_loads)
            {
                TORCH_CHECK(step.m_work_condition.m_load_parameters.contains(load), "Unknown load: ", load);
            }
            steps.push_back(&step);
        }
        return steps;
    }
} // namespace torchfea
