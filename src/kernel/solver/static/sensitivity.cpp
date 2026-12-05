#include "solver/static/sensitivity.h"
#include "solver/static/solver.h"
#include "utils/tensor.h"
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>

namespace torchfea
{
    namespace
    {
        using torch::autograd::variable_list;
        using torch::autograd::AutogradContext;

        /// Contracts the residual with the equilibrium adjoint before differentiating the design inputs.
        variable_list work_derivatives(const Assembly &p_assembly, const Tensor &p_gc, const Tensor &p_seed,
                                       const Tensor &p_residual, const variable_list &p_inputs)
        {
            const auto gc = p_gc.contiguous();
            const auto seed = p_seed.contiguous();
            const StaticImplicitSolver solver;
            const auto adjoint = solver.solve_adjoint(
                p_assembly, Eigen::Map<const Vector>(gc.const_data_ptr<double>(), gc.numel()),
                Eigen::Map<const Vector>(seed.const_data_ptr<double>(), seed.numel()));
            const auto weights = at::tensor(at::ArrayRef<double>(adjoint.data(), adjoint.size()), at::kDouble);
            // Seeding R by W computes the derivative of W.T R with W held fixed.
            variable_list gradients(p_inputs.size());
            if (p_residual.requires_grad())
                gradients = torch::autograd::grad({p_residual}, p_inputs, {weights}, false, false, true);
            for (size_t i = 0; i < gradients.size(); ++i)
                if (!gradients[i].defined())
                    gradients[i] = at::zeros_like(p_inputs[i]);
            return gradients;
        }

        struct AssemblySnapshot : torch::CustomClassHolder
        {
            explicit AssemblySnapshot(std::shared_ptr<const Assembly> p_assembly)
                : m_assembly(std::move(p_assembly)) {}
            std::shared_ptr<const Assembly> m_assembly;
        };

        class Equilibrium : public torch::autograd::Function<Equilibrium>
        {
          public:
            static Tensor forward(AutogradContext *p_ctx, std::shared_ptr<const Assembly> p_assembly,
                                  const Tensor &p_gc, const Tensor &p_nodes, const Tensor &p_loads)
            {
                p_ctx->saved_data["assembly"] = at::IValue::make_capsule(
                    c10::make_intrusive<AssemblySnapshot>(std::move(p_assembly)));
                p_ctx->save_for_backward({p_gc, p_nodes, p_loads});
                return p_gc.view_as(p_gc);
            }

            static variable_list backward(AutogradContext *p_ctx, variable_list p_seeds)
            {
                at::AutoGradMode grad(true);
                const auto snapshot = p_ctx->saved_data.at("assembly").toCapsule();
                const auto &assembly = *static_cast<AssemblySnapshot &>(*snapshot).m_assembly;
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
                    const auto gradients = work_derivatives(assembly, gc, p_seeds.front(), residual, inputs);
                    if (nodes.requires_grad())
                        result[2] = gradients.front();
                    if (loads.requires_grad())
                        result[3] = gradients.back();
                }
                return result;
            }
        };
    }

    Tensor equilibrium(std::shared_ptr<const Assembly> p_assembly, const Tensor &p_gc,
                       const Tensor &p_nodes, const Tensor &p_loads)
    {
        return Equilibrium::apply(std::move(p_assembly), p_gc, p_nodes, p_loads);
    }

    Tensor get_sensitivity(const Assembly &p_assembly, const Assembly &p_design_assembly,
                           const Tensor &p_gc, const Tensor &p_design, const Tensor &p_objective,
                           const Tensor &p_nodes, const Tensor &p_loads)
    {
        TORCH_CHECK_VALUE(p_objective.numel() == 1 && p_objective.requires_grad(),
                          "Expected a scalar objective depending on GC");
        const auto partials = torch::autograd::grad({p_objective}, {p_gc, p_design}, {}, true, false, true);
        TORCH_CHECK_VALUE(partials[0].defined(), "Objective function must depend on the equilibrium coordinates");
        const auto residual = p_design_assembly.assemble_force(p_gc, p_nodes, p_loads);
        const auto work = work_derivatives(p_assembly, p_gc, partials[0], residual, {p_design}).front();
        return partials[1].defined() ? work + partials[1] : work;
    }
}
