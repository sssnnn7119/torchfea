#include "sensitivity_analyzer.h"

#include "solver/sparse_solver.h"

#include <torch/csrc/autograd/autograd.h>

#include <algorithm>
#include <memory>
#include <numeric>
#include <set>

namespace torchfea
{
    namespace
    {
        /// Factorizes the stiffness at a converged equilibrium.
        /// @param[in] p_assembly Prepared model with the step's active loads.
        /// @param[in] p_gc Accepted displacements.
        /// @return Reusable numerical factors for the selected step.
        std::unique_ptr<SparseSolver> factorize_stiffness_matrix(const Assembly &p_assembly, const torch::Tensor &p_gc)
        {
            const torch::NoGradGuard numeric_phase;
            const auto system = p_assembly.assemble_gc_system(p_gc);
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
        /// @param[in] p_output Residual already evaluated on the graph.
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
            const auto column =
                torch::autograd::grad({grad_inputs[p_index]}, {grad_outputs}, {}, false, false, true).front();
            return column.defined() ? column : torch::zeros_like(p_output);
        }

        /// Expand a request for complete load blocks into the same column layout as a sparse request.
        /// @param[in] p_step Solved step providing the actual parameter counts.
        /// @param[in] p_loads Loads to include in full.
        /// @return Original parameter indices by load.
        LoadColumns full_columns(const StaticResult &p_step, const std::vector<std::string> &p_loads)
        {
            LoadColumns columns;
            for (const auto &name : p_loads)
            {
                auto &indices = columns[name];
                indices.resize(p_step.m_work_condition.m_load_parameters.at(name)->m_values.numel());
                std::iota(indices.begin(), indices.end(), int64_t{0});
            }
            return columns;
        }

        /// Bind one parameter leaf per requested load, in the same order as the Jacobian blocks.
        /// @param[in,out] p_assembly Assembly with the current step applied.
        /// @param[in] p_columns Requested columns grouped by load.
        /// @return Full parameter leaves for differentiating the original load law.
        std::vector<torch::Tensor> bind_loads(Assembly &p_assembly, const LoadColumns &p_columns)
        {
            std::vector<std::string> names;
            names.reserve(p_columns.size());
            for (const auto &[name, columns] : p_columns)
            {
                names.push_back(name);
            }
            return p_assembly.enable_load_gradients(names);
        }

        /// Compute only the requested displacement derivatives in one multi-RHS solve.
        /// @param[in,out] p_assembly Assembly with this step's loads already applied.
        /// @param[in] p_gc Equilibrium displacement for this step.
        /// @param[in] p_columns Original parameter indices in callback order for each load.
        /// @param[in,out] p_K_solver Stiffness factors for this equilibrium.
        /// @return Compact detached CPU blocks indexed by load name.
        std::map<std::string, torch::Tensor> compute_jacobian(Assembly &p_assembly, const torch::Tensor &p_gc,
                                                              const LoadColumns &p_columns, SparseSolver &p_K_solver)
        {
            const auto leaves = bind_loads(p_assembly, p_columns);
            const auto R = p_assembly.assemble_gc_force(p_gc);
            std::vector<torch::Tensor> Rdp_cols;
            size_t i = 0;
            for (const auto &[name, indices] : p_columns)
            {
                const auto &parameters = leaves[i++];
                for (const auto index : indices)
                {
                    Rdp_cols.push_back(jvp(R, parameters, index));
                }
            }
            const auto Rdp = Rdp_cols.empty() ? p_gc.new_zeros({p_gc.numel(), 0}) : torch::stack(Rdp_cols, 1);
            const auto jacobian = -p_K_solver.solve(Rdp).detach();
            std::map<std::string, torch::Tensor> blocks;
            int64_t offset = 0;
            for (const auto &[name, indices] : p_columns)
            {
                blocks.emplace(name, jacobian.narrow(1, offset, indices.size()));
                offset += indices.size();
            }
            return blocks;
        }

        /// Accumulate the Jacobian contribution to the displacement and design gradients.
        /// Each column j satisfies R_u J_j + R_{p_j} = 0. Contract this equation with its
        /// adjoint before differentiating, so the graph never contains a stiffness derivative.
        /// @param[in] p_state Equilibrium and compact Jacobian blocks after the objective backward.
        /// @param[in] p_columns Original parameter indices in each compact block.
        /// @param[in] p_loads Parameter leaves used to assemble the residual, in block order.
        /// @param[in] p_residual Differentiable reduced residual at the equilibrium.
        /// @param[in] p_design Design leaf shared across work conditions.
        /// @param[in,out] p_solver Stiffness factors used to compute the Jacobian.
        void accumulate_jacobian_adjoint(const StaticSensitivityState &p_state, const LoadColumns &p_columns,
                                         const std::vector<torch::Tensor> &p_loads, const torch::Tensor &p_residual,
                                         const torch::Tensor &p_design, SparseSolver &p_solver)
        {
            struct Direction
            {
                torch::Tensor m_response;
                torch::Tensor m_parameters;
                int64_t m_index;
            };
            std::vector<Direction> directions;
            std::vector<torch::Tensor> rhs;
            size_t load = 0;
            for (const auto &[name, indices] : p_columns)
            {
                const auto &parameters = p_loads[load++];
                const auto &block = p_state.m_jacobian.at(name);
                if (!block.grad().defined())
                {
                    continue;
                }
                for (size_t j = 0; j < indices.size(); ++j)
                {
                    const auto column = block.grad().select(1, j);
                    if (column.any().item<bool>())
                    {
                        directions.push_back({block.detach().select(1, j), parameters, indices[j]});
                        rhs.push_back(column);
                    }
                }
            }
            if (rhs.empty())
            {
                return;
            }
            const auto adjoints = p_solver.solve(torch::stack(rhs, 1));
            const auto &gc = p_state.m_gc;
            for (size_t j = 0; j < directions.size(); ++j)
            {
                const auto &[response, parameters, index] = directions[j];
                const auto partials =
                    torch::autograd::grad({p_residual}, {gc, parameters}, {adjoints.select(1, j)}, true, true, true);
                // Keep both terms for displacement- and design-dependent loads such as pressure.
                auto work = gc.new_zeros({});
                if (partials[0].defined())
                {
                    work = partials[0].dot(response);
                }
                if (partials[1].defined())
                {
                    work = work + partials[1][index];
                }
                if (work.requires_grad())
                {
                    // Release this column's derivative graph before building the next one.
                    torch::autograd::backward({-work}, {}, true, false, {gc, p_design});
                }
            }
        }
    } // namespace

    StaticSensitivityAnalyzer::StaticSensitivityAnalyzer(const AssemblyDefinition &p_definition,
                                                         const std::vector<StaticResult> &p_results)
        : m_definition(p_definition.clone()), m_model_hash(this->m_definition->get_model_hash())
    {
        for (const auto &result : p_results)
        {
            this->add_result(result);
        }
    }

    void StaticSensitivityAnalyzer::add_result(const StaticResult &p_result)
    {
        const auto &name = p_result.m_work_condition.m_name;
        TORCH_CHECK(p_result.m_model_hash == this->m_model_hash, "Result model hash mismatch for ", name);
        auto result = p_result;
        if (result.m_gc.defined())
        {
            result.m_gc = result.m_gc.detach().cpu().clone();
        }
        result.m_work_condition = p_result.m_work_condition.detached_copy();
        TORCH_CHECK(this->m_results.emplace(name, std::move(result)).second, "Duplicate work condition: ", name);
    }

    std::shared_ptr<Assembly> StaticSensitivityAnalyzer::_build_assembly(
        const torch::Tensor &p_design,
        const std::function<void(AssemblyDefinition &, const torch::Tensor &)> &p_apply_design) const
    {
        const at::AutoGradMode grad(static_cast<bool>(p_apply_design));
        auto definition = *this->m_definition;
        if (p_apply_design)
        {
            p_apply_design(definition, p_design);
            TORCH_CHECK(definition.get_model_hash() == this->m_model_hash,
                        "Design model hash mismatch. Supply the parameter values used at equilibrium.");
        }
        auto assembly = definition.create_component();
        assembly->initialize();
        assembly->prepare();
        return assembly;
    }

    std::map<std::string, std::map<std::string, torch::Tensor>> StaticSensitivityAnalyzer::get_jacobian(
        const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads) const
    {
        const auto steps = this->_get_results(p_steps, p_loads);
        const auto assembly = this->_build_assembly();
        const at::AutoGradMode enable_grad(true);
        std::map<std::string, std::map<std::string, torch::Tensor>> result;
        // All solved steps of this assembly have the same load names.
        auto load_names = p_loads;
        if (load_names.empty())
        {
            for (const auto &[name, parameters] : steps.front().get().m_work_condition.m_load_parameters)
            {
                load_names.push_back(name);
            }
        }
        for (const StaticResult &step : steps)
        {
            // Reuse the CPU assembly across steps. Only the Jacobian blocks outlive this iteration.
            auto &blocks = result[step.m_work_condition.m_name];
            if (!load_names.empty())
            {
                assembly->apply(nullptr, step.m_work_condition, 1.);
                const auto K_solver = factorize_stiffness_matrix(*assembly, step.m_gc);
                blocks = compute_jacobian(*assembly, step.m_gc, full_columns(step, load_names), *K_solver);
            }
        }
        return result;
    }

    torch::Tensor StaticSensitivityAnalyzer::get_sensitivity(
        const std::vector<std::string> &p_steps, const torch::Tensor &p_design,
        const std::function<void(AssemblyDefinition &, const torch::Tensor &)> &p_apply_design,
        const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective) const
    {
        const auto steps = this->_get_results(p_steps, {});
        TORCH_CHECK(p_design.defined() && p_design.is_floating_point(), "Expected floating design variables.");
        const at::AutoGradMode enable_grad(true);
        const auto design_vars_grad = p_design.detach().cpu().clone().requires_grad_(true);
        const auto assembly = this->_build_assembly(design_vars_grad, p_apply_design);

        // The objective only needs the displacement leaves. Factorize after its first backward pass.
        std::map<std::string, StaticSensitivityState> fe_results;
        std::vector<torch::Tensor> inputs{design_vars_grad};
        for (const StaticResult &step : steps)
        {
            auto &state = fe_results.try_emplace(step.m_work_condition.m_name, *assembly, step).first->second;
            state.m_gc.requires_grad_(true);
            inputs.push_back(state.m_gc);
        }

        // Compute the objective once for all selected work conditions.
        const auto objective = p_objective(fe_results);
        TORCH_CHECK(objective.defined() && objective.numel() == 1 && objective.is_floating_point(),
                    "Expected one floating scalar objective.");

        // Backward pass 1: d_Obj/d_Vars and d_Obj/d_U.
        TORCH_CHECK(objective.requires_grad(), "Objective function must depend on the displacement GC.");
        torch::autograd::backward({objective}, {}, true, false, inputs);
        bool depends_on_gc = false;
        for (std::size_t idx = 0; idx < steps.size(); ++idx)
        {
            const auto &fe_result = fe_results.at(p_steps[idx]);
            const auto &GC_grad = fe_result.m_gc;

            // Adjoint equation solve: K * W = -d_Obj/d_U.
            if (!GC_grad.grad().defined())
            {
                continue;
            }
            depends_on_gc = true;
            // Only one stiffness factorization lives at a time, even for large work-condition trees.
            const auto &active = fe_result.apply();
            const auto K_solver = factorize_stiffness_matrix(active, GC_grad);
            const auto W_tensor = K_solver->solve(-GC_grad.grad());

            // Backward pass 2: total sensitivity from W^T * R.
            const auto R = active.assemble_gc_force(GC_grad);
            const auto work = W_tensor.dot(R);
            if (work.requires_grad())
            {
                torch::autograd::backward({work}, {}, idx + 1 < steps.size(), false, {design_vars_grad});
            }
        }
        TORCH_CHECK(depends_on_gc, "Objective function must depend on the displacement GC.");
        return design_vars_grad.grad().defined() ? design_vars_grad.grad().clone().detach()
                                                 : torch::zeros_like(design_vars_grad);
    }

    torch::Tensor StaticSensitivityAnalyzer::get_jacobian_sensitivity(
        const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads, const torch::Tensor &p_design,
        const std::function<void(AssemblyDefinition &, const torch::Tensor &)> &p_apply_design,
        const std::function<torch::Tensor(const std::map<std::string, StaticSensitivityState> &)> &p_objective,
        const JacobianColumns &p_columns) const
    {
        TORCH_CHECK(p_columns.empty() || p_loads.empty(), "Select either whole loads or individual columns.");
        const auto steps = this->_get_results(p_steps, p_loads);
        auto columns = p_columns;
        for (const auto &[name, loads] : p_columns)
        {
            TORCH_CHECK(std::ranges::find(p_steps, name) != p_steps.end(), "Unselected work condition: ", name);
            const auto &parameters = this->m_results.at(name).m_work_condition.m_load_parameters;
            for (const auto &[load, indices] : loads)
            {
                const auto it = parameters.find(load);
                TORCH_CHECK(it != parameters.end(), "Unknown load: ", load);
                TORCH_CHECK(!indices.empty() &&
                                std::set<int64_t>(indices.begin(), indices.end()).size() == indices.size(),
                            "Expected distinct Jacobian columns for ", load);
                for (const auto index : indices)
                {
                    TORCH_CHECK(index >= 0 && index < it->second->m_values.numel(), "Invalid Jacobian column ", index,
                                " for ", load, " in ", name);
                }
            }
        }
        TORCH_CHECK(p_design.defined() && p_design.is_floating_point(), "Expected floating design variables.");
        const at::AutoGradMode enable_grad(true);
        const auto design_vars_grad = p_design.detach().cpu().clone().requires_grad_(true);
        const auto assembly = this->_build_assembly(design_vars_grad, p_apply_design);

        // Set gradient tracking for each step's GC and Jacobians.
        std::map<std::string, StaticSensitivityState> fe_results;
        // A joint objective needs every requested response before any adjoint RHS is known.
        std::vector<std::unique_ptr<SparseSolver>> factors;
        factors.reserve(steps.size());
        std::vector<torch::Tensor> inputs{design_vars_grad};
        for (const StaticResult &step : steps)
        {
            auto &fe_result = fe_results.try_emplace(step.m_work_condition.m_name, *assembly, step).first->second;
            auto &requested = columns[step.m_work_condition.m_name];
            if (!p_loads.empty())
            {
                requested = full_columns(step, p_loads);
            }
            auto &solver = factors.emplace_back();
            if (!requested.empty())
            {
                solver = factorize_stiffness_matrix(fe_result.apply(), fe_result.m_gc);
                fe_result.m_jacobian = compute_jacobian(*assembly, fe_result.m_gc, requested, *solver);
            }

            // Prepare the autograd graph.
            fe_result.m_gc.requires_grad_(true);
            inputs.push_back(fe_result.m_gc);
            for (auto &[name, value] : fe_result.m_jacobian)
            {
                value.requires_grad_(true);
                inputs.push_back(value);
            }
        }

        // Compute the objective once for all selected work conditions.
        const auto objective = p_objective(fe_results);
        TORCH_CHECK(objective.defined() && objective.numel() == 1 && objective.is_floating_point(),
                    "Expected one floating scalar objective.");

        // Seed the direct design, displacement and Jacobian partials together.
        if (objective.requires_grad())
        {
            torch::autograd::backward({objective}, {}, true, false, inputs);
        }
        for (std::size_t idx = 0; idx < steps.size(); ++idx)
        {
            const auto &state = fe_results.at(p_steps[idx]);
            const auto &gc = state.m_gc;
            auto solver = std::move(factors[idx]);
            if (!solver && (!gc.grad().defined() || !gc.grad().any().item<bool>()))
            {
                continue;
            }
            const auto &active = state.apply();
            if (!solver)
            {
                solver = factorize_stiffness_matrix(active, gc);
            }
            const auto &requested = columns.at(p_steps[idx]);
            const auto parameters = bind_loads(*assembly, requested);
            const auto residual = active.assemble_gc_force(gc);
            if (!residual.requires_grad())
            {
                continue;
            }
            if (!requested.empty())
            {
                accumulate_jacobian_adjoint(state, requested, parameters, residual, design_vars_grad, *solver);
                if (!gc.grad().defined() || !gc.grad().any().item<bool>())
                {
                    continue;
                }
            }
            // The displacement partial now includes the Jacobian correction. Solve their sum once.
            const auto adjoint = solver->solve(-gc.grad());
            solver.reset();
            torch::autograd::backward({residual}, {adjoint}, idx + 1 < steps.size(), false, {design_vars_grad});
        }
        return design_vars_grad.grad().defined() ? design_vars_grad.grad().clone().detach()
                                                 : torch::zeros_like(design_vars_grad);
    }

    std::vector<std::reference_wrapper<const StaticResult>> StaticSensitivityAnalyzer::_get_results(
        const std::vector<std::string> &p_steps, const std::vector<std::string> &p_loads) const
    {
        TORCH_CHECK(!p_steps.empty(), "Select at least one work condition.");
        TORCH_CHECK(std::set<std::string>(p_loads.begin(), p_loads.end()).size() == p_loads.size(),
                    "Duplicate load name.");
        std::set<std::string> selected;
        std::vector<std::reference_wrapper<const StaticResult>> steps;
        steps.reserve(p_steps.size());
        for (const auto &name : p_steps)
        {
            TORCH_CHECK(selected.insert(name).second, "Duplicate work condition: ", name);
            const auto found = this->m_results.find(name);
            TORCH_CHECK(found != this->m_results.end(), "Unknown work condition: ", name);
            const auto &step = found->second;
            TORCH_CHECK(step.m_converged && step.m_gc.defined(), "Unconverged work condition: ", name);
            for (const auto &load : p_loads)
            {
                TORCH_CHECK(step.m_work_condition.m_load_parameters.contains(load), "Unknown load: ", load);
            }
            steps.emplace_back(step);
        }
        return steps;
    }
} // namespace torchfea
