#include "bindings/materials.h"
#include "model/elements/materials/linear.h"
#include <torch/library.h>
namespace torchfea
{
    namespace
    {
        Tensor parameter_field(const Tensor &p_value, const Tensor &p_f)
        {
            const auto value = p_value.to(p_f.options());
            const auto points = p_f.size(0), elements = p_f.size(1);
            if (value.numel() == 1)
                return value.reshape({1, 1}).expand({points, elements}).reshape({-1});
            if (value.dim() == 1 && value.numel() == points)
                return value.view({-1, 1}).expand({points, elements}).reshape({-1});
            if (value.dim() == 1 && value.numel() == elements)
                return value.expand({points, elements}).reshape({-1});
            TORCH_CHECK_VALUE(value.dim() == 2 && value.size(0) == points && value.size(1) == elements,
                              "Cannot broadcast material parameter to the deformation field");
            return value.reshape({-1});
        }

        MaterialResponse linear_response(const Tensor &p_f, const Tensor &p_lambda, const Tensor &p_mu,
                                         bool p_tangent)
        {
            TORCH_CHECK_VALUE(p_f.dim() == 4 && p_f.size(2) == 3 && p_f.size(3) == 3,
                              "Expected deformation gradients [gauss, element, 3, 3]");
            return linear_elastic_response(p_f.transpose(-1, -2).reshape({-1, 3, 3}),
                                           parameter_field(p_lambda, p_f), parameter_field(p_mu, p_f),
                                           p_tangent, p_tangent);
        }

        Tensor linear_energy(const Tensor &p_f, const Tensor &p_lambda, const Tensor &p_mu)
        {
            return linear_response(p_f, p_lambda, p_mu, false)
                .m_energy_density.view({p_f.size(0), p_f.size(1)});
        }

        std::tuple<Tensor, Tensor> linear_constitutive(const Tensor &p_f, const Tensor &p_lambda,
                                                       const Tensor &p_mu)
        {
            const auto response = linear_response(p_f, p_lambda, p_mu, true);
            return {response.m_stress.reshape_as(p_f), response.m_elasticity.transpose(-2, -1)
                                                           .reshape({p_f.size(0), p_f.size(1), 3, 3, 3, 3})
                                                           .contiguous()};
        }
        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("linear_elastic_energy(Tensor F, Tensor lame_lambda, Tensor mu) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(linear_energy)));
            m.def(
                "linear_elastic_constitutive(Tensor F, Tensor lame_lambda, Tensor mu) -> (Tensor, Tensor)",
                torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(linear_constitutive)));
        }
    } // namespace
} // namespace torchfea
