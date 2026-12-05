#include "solver/static/jacobian_sensitivity.h"
#include "utils/tensor.h"
#include <torch/csrc/autograd/autograd.h>
#include <torch/library.h>

namespace torchfea
{
    namespace
    {
        using Tensors = torch::autograd::variable_list;

        /// Computes a Jacobian-vector product without materializing the Jacobian.
        Tensor directional_derivative(const Tensor &p_output, const Tensors &p_inputs,
                                      const Tensors &p_directions)
        {
            if (!p_output.requires_grad())
                return at::zeros_like(p_output);
            const auto seed = at::zeros_like(p_output).requires_grad_(true);
            const auto partials = torch::autograd::grad({p_output}, p_inputs, {seed}, true, true, true);
            auto product = seed.sum() * 0;
            for (size_t i = 0; i < partials.size(); ++i)
                if (partials[i].defined())
                    product = product + (partials[i] * p_directions[i]).sum();
            return torch::autograd::grad({product}, {seed}, {}, true, true).front();
        }

        /// Collects objective partials with respect to the equilibrium and the requested load columns.
        std::tuple<Tensor, Tensor> objective_partials(const Tensor &p_objective, const Tensor &p_gc,
                                                      at::TensorList p_jacobians)
        {
            Tensors inputs{p_gc};
            inputs.insert(inputs.end(), p_jacobians.begin(), p_jacobians.end());
            const auto gradients = torch::autograd::grad({p_objective}, inputs, {}, true, false, true);
            Tensors columns;
            for (size_t i = 1; i < inputs.size(); ++i)
                columns.push_back(gradients[i].defined() ? gradients[i] : at::zeros_like(inputs[i]));
            return {gradients[0].defined() ? gradients[0] : at::zeros_like(p_gc),
                    columns.empty() ? p_gc.new_empty({p_gc.numel(), 0}) : at::cat(columns, 1)};
        }

        /// Computes the load-direction residual work and the associated stiffness-derivative right-hand side.
        std::tuple<Tensor, Tensor> jacobian_work(const Tensor &p_residual, const Tensor &p_gc,
                                                 const Tensor &p_loads, const Tensor &p_jacobian,
                                                 const Tensor &p_adjoint)
        {
            auto work = p_gc.new_zeros({});
            auto rhs = at::zeros_like(p_gc);
            for (int64_t i = 0; i < p_loads.numel(); ++i)
            {
                const auto adjoint = p_adjoint.select(1, i);
                if (!adjoint.any().item<bool>())
                    continue;
                auto unit = at::zeros_like(p_loads);
                unit[i].fill_(1);
                // D_p R includes both the direct load derivative and K times the equilibrium Jacobian.
                const auto total =
                    directional_derivative(p_residual, {p_gc, p_loads}, {p_jacobian.select(1, i), unit});
                work = work - (adjoint * total).sum();
                // For fixed J_i and W_i, D_u(D_p R) W_i equals (D_p K) W_i.
                rhs = rhs + directional_derivative(total, {p_gc}, {adjoint}).detach();
            }
            return {work, rhs};
        }

        Tensor design_derivative(const Tensor &p_work, const Tensor &p_design)
        {
            if (!p_work.requires_grad())
                return at::zeros_like(p_design);
            const auto gradient = torch::autograd::grad({p_work}, {p_design}, {}, false, false, true).front();
            return gradient.defined() ? gradient : at::zeros_like(p_design);
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("objective_partials",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(objective_partials)));
            m.def("jacobian_work",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(jacobian_work)));
            m.def("design_derivative",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(design_derivative)));
        }
    } // namespace
} // namespace torchfea
