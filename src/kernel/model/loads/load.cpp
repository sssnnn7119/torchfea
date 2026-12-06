#include "model/loads/load.h"
#include "model/assembly_definition.h"
#include "utils/tensor.h"
#include <torch/library.h>

namespace torchfea
{
        /// Computes the signed work of a force or moment in reference-point coordinates.
        /// @param[in] p_coordinates Reference-point translation followed by rotation.
        /// @param[in] p_components Three components in global axes.
        /// @param[in] p_moment Selects the rotational components for an applied moment.
        /// @return Scalar potential in the editable load convention.
        Tensor reference_work(const Tensor &p_coordinates, const Tensor &p_components, bool p_moment)
        {
            return (p_coordinates.narrow(0, p_moment ? 3 : 0, 3) * p_components).sum();
        }
        /// Scales a scalar load potential or the value fields of an indexed force and optional tangent.
        /// @param[in] p_fields Potential alone or alternating indices and values.
        /// @param[in] p_load Load definition storing the current scalar continuation factor.
        /// @return Scaled fields in the original order.
        std::vector<Tensor> scale_load(at::TensorList p_fields, const c10::intrusive_ptr<DefinitionFields> &p_load)
        {
            auto result = p_fields.vec();
            TORCH_CHECK_VALUE(result.size() == 1 || result.size() == 2 || result.size() == 4,
                              "Invalid load fields");
            const size_t first = result.size() == 1 ? 0 : 1;
            const auto value = p_load->read(&LoadMembers::m_continuation_factor);
            const auto factor = value.isTensor() ? value.toTensor().to(result[first])
                                                  : at::scalar_tensor(value.toScalar(), result[first].options());
            for (size_t i = first; i < result.size(); i += 2)
                result[i] = result[i] * factor;
            return result;
        }
        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("scale_load",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(scale_load)));
        }
}
