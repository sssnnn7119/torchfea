#include "assembly/loads/base.h"

#include "assembly/assembly.h"

namespace torchfea
{
    torch::Tensor BaseLoadRuntime::_field(const torch::Tensor &p_value, const int64_t p_size) const
    {
        TORCH_CHECK(p_value.defined() && p_value.is_floating_point() && p_value.numel() == p_size,
                    "Expected a floating load field with ", p_size, " entries.");
        return p_value.to(this->m_device, torch::kDouble).reshape({p_size});
    }

    std::shared_ptr<BaseLoadRuntime> BaseLoad::build_runtimes(const AssemblyRuntime &p_runtime)
    {
        const auto runtime = this->create_runtime(p_runtime.get_device());
        TORCH_CHECK(runtime, "Cannot prepare an empty runtime.");
        runtime->prepare_geometry(p_runtime);
        return runtime;
    }
} // namespace torchfea
