#include "assembly/reference_point.h"

#include "assembly/assembly.h"

namespace torchfea
{

    torch::Tensor ReferencePointRuntime::get_node() const
    {
        const at::AutoGradMode guard(true);
        TORCH_CHECK(this->m_node.defined(), "The reference point has no prepared position.");
        return this->m_node.clone();
    }
    ReferencePointRuntime::ReferencePointRuntime(const ReferencePointDefinition &, const ReferencePointParameters &p_parameters,
                                       const AssemblyRuntime &p_runtime)
    {
        const auto &node = p_parameters.m_node;
        TORCH_CHECK(node.defined() && node.is_floating_point() && node.sizes() == at::IntArrayRef{3},
                    "Reference point requires a floating position [3].");
        this->m_node = node.to(p_runtime.get_device(), torch::kDouble).clone();
        this->m_device = this->m_node.device();
    }
}  // namespace torchfea
