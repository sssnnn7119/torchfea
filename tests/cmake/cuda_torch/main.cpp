#include <ATen/ATen.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/cuda.h>

#include <iostream>

/// Verifies CPU math and CUDA backend registration without requiring a physical GPU.
int main()
{
    const auto values = at::ones({2, 3}, at::TensorOptions().dtype(at::kDouble));
    const auto expected = at::full({2, 2}, 3., values.options());
    TORCH_CHECK(at::equal(values.matmul(values.t()), expected));
    TORCH_CHECK(c10::impl::hasDeviceGuardImpl(c10::DeviceType::CUDA),
                "The CUDA backend was discarded while linking the prebuilt Torch libraries");
    const bool available = torch::cuda::is_available();
    if (available)
    {
        const auto cuda_values = values.to(at::kCUDA);
        TORCH_CHECK(at::equal(cuda_values.matmul(cuda_values.t()).cpu(), expected));
    }
    std::cout << "Prebuilt CUDA Torch linked successfully; GPU available: " << available << '\n';
    return 0;
}
