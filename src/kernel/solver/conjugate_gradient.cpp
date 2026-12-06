#include "solver/conjugate_gradient.h"
#include <ATen/core/grad_mode.h>
#include <torch/library.h>

namespace torchfea
{
    namespace
    {
        /// Solves one right-hand side, using the Hermitian inner product for complex systems.
        Tensor solve_column(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                            double p_tolerance, int64_t p_max_iterations)
        {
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
    }

    Tensor conjugate_gradient(const Tensor &p_matrix, const Tensor &p_rhs, const Tensor &p_initial,
                              double p_tolerance, int64_t p_max_iterations)
    {
        at::NoGradGuard guard;
        TORCH_CHECK_VALUE(p_initial.sizes() == p_rhs.sizes(),
                          "CG initial guess must have the same shape as the right-hand side");
        TORCH_CHECK_VALUE((p_rhs.dim() == 1 || p_rhs.dim() == 2) && p_matrix.dim() == 2 &&
                              p_matrix.size(0) == p_rhs.size(0) && p_matrix.size(1) == p_rhs.size(0),
                          "Invalid CG dimensions");
        TORCH_CHECK_VALUE(p_tolerance >= 0 && p_max_iterations >= 0,
                          "CG requires nonnegative max_iter and tol");
        if (p_rhs.dim() == 1)
            return solve_column(p_matrix, p_rhs, p_initial, p_tolerance, p_max_iterations);
        auto result = at::empty_like(p_rhs);
        for (int64_t column = 0; column < p_rhs.size(1); ++column)
            result.select(1, column).copy_(solve_column(p_matrix, p_rhs.select(1, column),
                                                        p_initial.select(1, column), p_tolerance,
                                                        p_max_iterations));
        return result;
    }
    /// Adapts a public RHS and optional initial guess to the matrix solve precision and device.
    Tensor solve_cg(const Tensor &p_matrix, const Tensor &p_rhs, const std::optional<Tensor> &p_initial,
                    c10::Device p_device, double p_tolerance, int64_t p_max_iterations, bool p_preserve_dtype)
    {
        auto dtype = at::promote_types(p_matrix.scalar_type(), p_rhs.scalar_type());
        if (!c10::isFloatingType(dtype) && !c10::isComplexType(dtype))
            dtype = c10::get_default_dtype_as_scalartype();
        const auto rhs = p_rhs.to(p_device, dtype);
        const auto initial = p_initial ? p_initial->to(rhs).clone() : at::zeros_like(rhs);
        auto result = conjugate_gradient(p_matrix.to(p_device, dtype), rhs, initial, p_tolerance, p_max_iterations);
        if (p_preserve_dtype && p_rhs.is_floating_point() && result.is_floating_point())
            return result.to(at::kCPU, p_rhs.scalar_type());
        return result.cpu();
    }

    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("solve_cg", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(solve_cg)));
        m.def("conjugate_gradient(Tensor matrix, Tensor rhs, Tensor initial, float tol, int max_iter) -> "
              "Tensor",
              torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(conjugate_gradient)));
    }
} // namespace torchfea
