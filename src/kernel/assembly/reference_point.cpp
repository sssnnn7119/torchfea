#include "assembly/reference_point.h"

#include "assembly/assembly_runtime.h"

namespace torchfea
{
    torch::Tensor ReferencePoint::get_node() const
    {
        const at::AutoGradMode guard(true);
        TORCH_CHECK(this->_get_runtime().m_node.defined(),
                    "Update the reference point before querying its position.");
        return this->_get_runtime().m_node.clone();
    }
    void ReferencePoint::update(const AssemblyRuntime &p_runtime)
    {
        const at::AutoGradMode guard(true);
        const auto &node = this->_get_parameters().m_node;
        TORCH_CHECK(node.defined() && node.is_floating_point() && node.sizes() == at::IntArrayRef{3},
                    "Reference point requires a floating position [3].");
        this->_get_runtime() = {node.to(p_runtime.get_device(), torch::kDouble).clone()};
    }
}  // namespace torchfea
