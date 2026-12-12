#include "part/elements/base.h"

namespace torchfea
{
    BaseElement::~BaseElement() = default;

    std::shared_ptr<const BaseElementRuntime> BaseElement::build_runtimes(const torch::Tensor &p_nodes,
                                                                         const int64_t p_offset)
    {
        const auto runtime = this->create_runtime(p_nodes, p_offset);
        TORCH_CHECK(runtime, "Cannot prepare an empty runtime.");
        runtime->prepare_geometry(p_nodes);
        return runtime;
    }
}  // namespace torchfea
