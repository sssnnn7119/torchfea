#include "bindings/hyperelastic.h"
#include "model/elements/materials/hyperelastic.h"
#include "model/elements/materials/isotropic.h"
#include <torch/library.h>

namespace torchfea
{
    namespace
    {
        using OptionalTensor = std::optional<Tensor>;
        IsotropicLaw material_law(int64_t law, at::TensorList parameters)
        {
            TORCH_CHECK_VALUE(law >= 0 && law <= static_cast<int64_t>(IsotropicLaw::Ogden),
                              "Unknown isotropic material law");
            const auto type = static_cast<IsotropicLaw>(law);
            TORCH_CHECK_VALUE(parameters.size() == (type == IsotropicLaw::Yeoh ? 4 : 3),
                              "Wrong number of material parameters");
            return type;
        }

        Tensor energy(const Tensor &F, at::TensorList parameters, int64_t law, const OptionalTensor &J)
        {
            return isotropic_energy(material_law(law, parameters), parameters, F, J);
        }

        std::tuple<Tensor, Tensor> constitutive(const Tensor &F, at::TensorList parameters, int64_t law,
                                                const OptionalTensor &J, const OptionalTensor &invF)
        {
            return isotropic_constitutive(material_law(law, parameters), parameters, F, J, invF);
        }

        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("isotropic_energy(Tensor F, Tensor[] parameters, int law, Tensor? J=None) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(energy)));
            m.def("isotropic_constitutive(Tensor F, Tensor[] parameters, int law, Tensor? J=None, Tensor? "
                  "invF=None) -> (Tensor, Tensor)",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(constitutive)));
            m.def("neo_energy(Tensor F, Tensor mu, Tensor kappa, bool logarithmic) -> Tensor",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(neo_energy)));
            m.def("neo_constitutive(Tensor F, Tensor mu, Tensor kappa, bool logarithmic, Tensor? J=None, "
                  "Tensor? Jneg=None, Tensor? invF=None, Tensor? I1=None) -> (Tensor, Tensor)",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(neo_constitutive)));
        }
    } // namespace
} // namespace torchfea
