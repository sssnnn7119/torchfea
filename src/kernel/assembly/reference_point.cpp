#include "assembly/reference_point.h"

#include "assembly/assembly.h"

namespace torchfea
{
    torch::Tensor ReferencePointRuntime::get_node() const
    {
        const at::AutoGradMode guard(true);
        TORCH_CHECK(this->m_node.defined(), "Update the reference point before querying its position.");
        return this->m_node.clone();
    }
    void ReferencePoint::update(const AssemblyRuntime &p_runtime)
    {
        this->get_runtime().update(this->_get_parameters(), p_runtime.get_device());
    }
    void ReferencePointRuntime::update(const ReferencePointParameters &p_parameters,
                                       const torch::Device p_device)
    {
        const at::AutoGradMode guard(true);
        const auto &node = p_parameters.m_node;
        TORCH_CHECK(node.defined() && node.is_floating_point() && node.sizes() == at::IntArrayRef{3},
                    "Reference point requires a floating position [3].");
        this->m_node = node.to(p_device, torch::kDouble).clone();
    }
}  // namespace torchfea
