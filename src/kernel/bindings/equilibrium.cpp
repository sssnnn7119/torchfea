#include "bindings/tensor_assembly.h"
#include "bindings/c_api.h"
#include "solver/static/solver.h"
#include "utils/tensor.h"
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>

namespace torchfea
{
    namespace
    {
        using torch::autograd::AutogradContext;
        using torch::autograd::variable_list;

        /// Applies the adjoint seed to the residual graph at fixed equilibrium coordinates.
        ///
        /// @param[in] p_residual Assembled force residual on the design graph.
        /// @param[in] p_adjoint Adjoint weights in independent coordinate order.
        /// @param[in] p_inputs Design tensors with respect to which the residual is differentiated.
        /// @return Design derivatives of W.T R, including zeros for disconnected inputs.
        variable_list work_derivatives(const Tensor &p_residual, const Tensor &p_adjoint,
                                       const variable_list &p_inputs)
        {
            // Seeding R by W computes the derivative of W.T R with W held fixed.
            variable_list gradients(p_inputs.size());
            if (p_residual.requires_grad())
                gradients = torch::autograd::grad({p_residual}, p_inputs, {p_adjoint}, false, false, true);
            for (size_t i = 0; i < gradients.size(); ++i)
                if (!gradients[i].defined())
                    gradients[i] = at::zeros_like(p_inputs[i]);
            return gradients;
        }

        struct SavedAssembly : torch::CustomClassHolder
        {
            /// Retains an immutable assembly for the autograd context.
            ///
            /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
            explicit SavedAssembly(std::shared_ptr<const AssemblySnapshot> p_assembly)
                : m_assembly(std::move(p_assembly)) {}
            std::shared_ptr<const AssemblySnapshot> m_assembly;
        };

        class Equilibrium : public torch::autograd::Function<Equilibrium>
        {
          public:
            /// Records the converged equilibrium state for reverse differentiation.
            ///
            /// @param[in,out] p_ctx Autograd context retaining the forward state.
            /// @param[in] p_assembly Geometry, constraints and loads of the analysis.
            /// @param[in] p_gc Independent generalized coordinates.
            /// @param[in] p_nodes Nodal coordinates in mesh order.
            /// @param[in] p_loads Load parameters in native assembly order.
            /// @return Equilibrium coordinates attached to the autograd graph.
            static Tensor forward(AutogradContext *p_ctx, std::shared_ptr<const AssemblySnapshot> p_assembly,
                                  const Tensor &p_gc, const Tensor &p_nodes, const Tensor &p_loads)
            {
                p_ctx->saved_data["assembly"] = at::IValue::make_capsule(
                    c10::make_intrusive<SavedAssembly>(std::move(p_assembly)));
                p_ctx->save_for_backward({p_gc, p_nodes, p_loads});
                return p_gc.view_as(p_gc);
            }

            /// Applies the equilibrium adjoint to upstream gradients.
            ///
            /// @param[in,out] p_ctx Autograd context retaining the forward state.
            /// @param[in] p_seeds Upstream derivatives for the forward outputs.
            /// @return Input gradients in forward argument order.
            static variable_list backward(AutogradContext *p_ctx, variable_list p_seeds)
            {
                at::AutoGradMode grad(true);
                const auto snapshot = p_ctx->saved_data.at("assembly").toCapsule();
                const auto &assembly = *static_cast<SavedAssembly &>(*snapshot).m_assembly;
                const auto saved = p_ctx->get_saved_variables();
                const auto gc = saved[0].detach().set_requires_grad(true);
                variable_list inputs, result(4);
                const auto nodes = saved[1].detach().set_requires_grad(saved[1].requires_grad());
                const auto loads = saved[2].detach().set_requires_grad(saved[2].requires_grad());
                if (nodes.requires_grad())
                    inputs.push_back(nodes);
                if (loads.requires_grad())
                    inputs.push_back(loads);
                if (!inputs.empty())
                {
                    const auto residual = assembly.assemble_force(gc, nodes, loads);
                    const auto adjoint = StaticImplicitSolver{}.solve_adjoint(assembly, gc, p_seeds.front());
                    const auto gradients = work_derivatives(residual, adjoint, inputs);
                    if (nodes.requires_grad())
                        result[2] = gradients.front();
                    if (loads.requires_grad())
                        result[3] = gradients.back();
                }
                return result;
            }
        };

        /// Attaches the native equilibrium adjoint to converged coordinates.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Equilibrium coordinates carrying the native backward rule.
        Tensor bind_equilibrium(int64_t p_id, const Tensor &p_gc, const Tensor &p_nodes,
                                const Tensor &p_loads)
        {
            auto assembly = get_tensor_assembly(p_id);
            check_assembly_inputs(*assembly, p_gc, p_nodes, p_loads);
            return Equilibrium::apply(std::move(assembly), p_gc, p_nodes, p_loads);
        }

        /// Computes the total objective derivative using the equilibrium adjoint.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_design_id Registered handle for the design assembly.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_design Tensor of design variables to differentiate.
        /// @param[in] p_objective Scalar objective on the caller's autograd graph.
        /// @param[in] p_nodes Nodal coordinates in mesh order.
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Total objective derivative using the equilibrium adjoint.
        Tensor sensitivity(int64_t p_id, int64_t p_design_id, const Tensor &p_gc, const Tensor &p_design,
                           const Tensor &p_objective, const Tensor &p_nodes, const Tensor &p_loads)
        {
            const auto design_assembly = get_tensor_assembly(p_design_id);
            check_assembly_inputs(*design_assembly, p_gc, p_nodes, p_loads);
            TORCH_CHECK_VALUE(p_objective.numel() == 1 && p_objective.requires_grad(),
                              "Expected a scalar objective depending on GC");
            const auto partials = torch::autograd::grad({p_objective}, {p_gc, p_design}, {}, true, false, true);
            TORCH_CHECK_VALUE(partials[0].defined(),
                              "Objective function must depend on the equilibrium coordinates");
            const auto residual = design_assembly->assemble_force(p_gc, p_nodes, p_loads);
            return StaticImplicitSolver{}.get_sensitivity(
                *get_tensor_assembly(p_id), p_gc, partials[0], partials[1],
                [&](const Tensor &p_adjoint) {
                    return work_derivatives(residual, p_adjoint, {p_design}).front();
                });
        }

        /// Computes the requested columns of the equilibrium Jacobian.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_columns Column indices in the requested order.
        /// @return Requested columns of the equilibrium Jacobian.
        Tensor jacobian(int64_t p_id, const Tensor &p_gc, at::IntArrayRef p_columns)
        {
            return StaticImplicitSolver{}.get_jacobian(*get_tensor_assembly(p_id), p_gc, p_columns);
        }

        /// Assembles the residual and sparse tangent at the supplied coordinates.
        ///
        /// @param[in] p_id Handle identifying a registered assembly snapshot.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return Residual, sparse tangent indices and tangent entries.
        std::tuple<Tensor, Tensor, Tensor> stiffness(int64_t p_id, const Tensor &p_gc)
        {
            return StaticImplicitSolver{}.get_stiffness_matrix(*get_tensor_assembly(p_id), p_gc);
        }

        /// Solves a tensor right-hand side with the active result's retained factorization.
        /// @param[in] p_rhs Vector or column block in reduced coordinates.
        /// @return Solution of the factorized linear system.
        Tensor solve_result_tangent(const Tensor &p_rhs)
        {
            return host_callback(TORCHFEA_SOLVE_TANGENT, p_rhs).toTensor();
        }

        /// Solves the transposed equilibrium system with the active result's retained factors.
        /// @param[in] p_rhs Vector or column block in reduced coordinates.
        /// @return Solution of the transposed linear system.
        Tensor solve_result_transposed_tangent(const Tensor &p_rhs)
        {
            return host_callback(TORCHFEA_SOLVE_TRANSPOSED_TANGENT, p_rhs).toTensor();
        }

        /// Evaluates load Jacobian columns using the caller's saved factors.
        /// @param[in] p_id Handle for the equilibrium assembly.
        /// @param[in] p_gc Solved independent coordinates.
        /// @param[in] p_columns Selected load parameter indices.
        /// @return Equilibrium derivatives in the requested column order.
        Tensor factorized_jacobian(int64_t p_id, const Tensor &p_gc, at::IntArrayRef p_columns)
        {
            return StaticImplicitSolver{}.get_jacobian(*get_tensor_assembly(p_id), p_gc, p_columns,
                                                       solve_result_tangent);
        }

        /// Computes and groups Jacobian columns by active load name in caller order.
        c10::Dict<std::string, Tensor> named_jacobian(int64_t p_id, const Tensor &p_gc,
                                                       const std::optional<std::vector<std::string>> &p_requested)
        {
            const auto assembly = get_tensor_assembly(p_id);
            std::map<std::string, std::pair<int64_t, int64_t>> ranges;
            std::vector<std::string> ordered;
            int64_t offset = 0;
            for (const auto &load : assembly->m_loads)
            {
                auto name = load.m_name.empty() ? "Pressure-" + std::to_string(ordered.size()) : load.m_name;
                const auto count = load.object().parameters().numel();
                ordered.push_back(name);
                ranges.emplace(std::move(name), std::pair{offset, count});
                offset += count;
            }
            const auto &names = p_requested ? *p_requested : ordered;
            std::vector<int64_t> columns, widths;
            for (const auto &name : names)
            {
                TORCH_CHECK_VALUE(ranges.contains(name), "Unknown active load: ", name);
                const auto [start, count] = ranges.at(name);
                for (int64_t i = 0; i < count; ++i) columns.push_back(start + i);
                widths.push_back(count);
            }
            const auto values = factorized_jacobian(p_id, p_gc, columns).split_with_sizes(widths, 1);
            c10::Dict<std::string, Tensor> result;
            for (size_t i = 0; i < names.size(); ++i)
                result.insert_or_assign(names[i], values[i]);
            return result;
        }

        /// Creates one independent load variable and its shaped views for a Jacobian adjoint.
        std::tuple<Tensor, std::vector<Tensor>> adjoint_load_views(at::TensorList p_parameters, const Tensor &p_like)
        {
            std::vector<Tensor> parts;
            std::vector<int64_t> widths;
            for (const auto &parameter : p_parameters)
            {
                parts.push_back(parameter.flatten());
                widths.push_back(parameter.numel());
            }
            auto loads = (parts.empty() ? p_like.new_empty({0}) : at::cat(parts)).detach().set_requires_grad(true);
            auto views = loads.split_with_sizes(widths);
            for (size_t i = 0; i < views.size(); ++i)
                views[i] = views[i].reshape_as(p_parameters[i]);
            return {loads, views};
        }

        /// Retrieves the graphs for the next solved state from the active language binding.
        /// @return Coordinate, load and residual tensors at this step's saved working conditions.
        JacobianSensitivityStep next_jacobian_step()
        {
            const auto values = host_callback(TORCHFEA_NEXT_JACOBIAN_STEP, {}).toTuple();
            const auto &items = values->elements();
            TORCH_CHECK_VALUE(items.size() == 5, "Expected five adjoint step fields");
            std::vector<Tensor> columns;
            for (const auto &column : items[1].toListRef())
                columns.push_back(column.toTensor());
            return {items[0].toTensor(), std::move(columns), items[2].toTensor(), items[3].toTensor(), items[4].toTensor()};
        }

        /// Dispatches the Jacobian adjoint using the binding's saved results.
        /// @param[in] p_objective Scalar objective on the caller's autograd graph.
        /// @param[in] p_design Independent design tensor.
        /// @param[in] p_steps Number of equilibria in objective order.
        /// @return Total derivative with respect to the design.
        Tensor jacobian_sensitivity(const Tensor &p_objective, const Tensor &p_design, int64_t p_steps)
        {
            const StaticImplicitSolver solver;
            if (p_steps == 1)
                return solver.get_jacobian_sensitivity(p_objective, p_design, next_jacobian_step(),
                                                       solve_result_transposed_tangent);
            return solver.get_jacobian_sensitivity_multistep(p_objective, p_design, p_steps,
                                                             next_jacobian_step, solve_result_transposed_tangent);
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("equilibrium(int model, Tensor gc, Tensor nodes, Tensor loads) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(bind_equilibrium)));
            m.def("get_jacobian(int model, Tensor gc, int[] columns) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(jacobian)));
            m.def("get_stiffness_matrix(int model, Tensor gc) -> (Tensor,Tensor,Tensor)",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(stiffness)));
            m.def(
                "get_jacobian.factorized(int model, Tensor gc, int[] columns) -> Tensor",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(factorized_jacobian)));
            m.def("named_load_jacobian(int model, Tensor gc, str[]? names) -> Dict(str, Tensor)",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(named_jacobian)));
            m.def("adjoint_load_views", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(adjoint_load_views)));
            m.def(
                "get_jacobian_sensitivity_multistep(Tensor objective, Tensor design, int steps) -> Tensor",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(jacobian_sensitivity)));
            m.def("get_sensitivity(int model, int design_model, Tensor gc, Tensor design, Tensor objective, "
                  "Tensor nodes, Tensor loads) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(sensitivity)));
        }
    } // namespace
} // namespace torchfea
