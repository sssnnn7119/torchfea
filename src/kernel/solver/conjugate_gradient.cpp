#include "solver/conjugate_gradient.h"
#include <ATen/core/grad_mode.h>
#include <torch/library.h>

namespace torchfea
{
    Tensor conjugate_gradient(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                              double p_tolerance, int64_t p_max_iterations)
    {
        at::NoGradGuard guard;
        TORCH_CHECK_VALUE(p_rhs.dim() == 1 && p_initial.sizes() == p_rhs.sizes() && p_matrix.dim() == 2 &&
                              p_matrix.size(0) == p_rhs.numel() && p_matrix.size(1) == p_rhs.numel(),
                          "Invalid CG dimensions");
        TORCH_CHECK_VALUE(p_tolerance >= 0 && p_max_iterations >= 0,
                          "CG requires nonnegative max_iter and tol");
        const auto norm_squared = at::real(at::vdot(p_rhs, p_rhs));
        if (norm_squared.item<double>() == 0)
            return at::zeros_like(p_rhs);
        auto solution = p_initial;
        auto residual = p_rhs - at::mm(p_matrix, solution.unsqueeze(1)).squeeze(1);
        auto direction = residual;
        auto squared = at::real(at::vdot(residual, residual));
        const auto threshold = p_tolerance * norm_squared;
        for (int64_t iteration = 0; iteration < p_max_iterations; ++iteration)
        {
            if ((squared <= threshold).item<bool>())
                break;
            const auto image = at::mm(p_matrix, direction.unsqueeze(1)).squeeze(1);
            const auto step = squared / at::real(at::vdot(direction, image));
            solution = solution + step * direction;
            residual = residual - step * image;
            const auto next = at::real(at::vdot(residual, residual));
            direction = residual + (next / squared) * direction;
            squared = next;
        }
        return solution;
    }
    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("conjugate_gradient(Tensor matrix, Tensor rhs, Tensor initial, float tol, int max_iter) -> "
              "Tensor",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(conjugate_gradient)));
    }
} // namespace torchfea
