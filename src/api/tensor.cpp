#include "common.h"

#include <cstring>

using namespace torchfea::detail;

namespace
{
    /// Copies caller data into a contiguous CPU tensor.
    /// @param[in] p_data Row-major scalar values.
    /// @param[in] p_count Number of scalar values.
    /// @param[in] p_shape Length of each axis.
    /// @param[in] p_rank Number of axes.
    /// @param[in] p_type Scalar type matching the C input array.
    /// @return Owned tensor handle.
    template <class T>
    torchfea_handle_tensor *copy_tensor(const T *p_data, const size_t p_count, const int64_t *p_shape,
                                        const size_t p_rank, const torch::ScalarType p_type)
    {
        require(p_rank <= 64 && (p_shape || !p_rank), "Invalid tensor rank or shape.");
        require(p_data || !p_count, "Missing tensor data.");
        size_t count = 1;
        for (size_t i = 0; i < p_rank; ++i)
        {
            require(p_shape[i] >= 0 && (!count || static_cast<uint64_t>(p_shape[i]) <=
                                                      std::numeric_limits<size_t>::max() / sizeof(T) / count),
                    "Invalid tensor shape.");
            count *= static_cast<size_t>(p_shape[i]);
        }
        require(count == p_count, "Tensor shape does not match the supplied element count.");
        auto value = torch::empty(at::IntArrayRef(p_shape, p_rank), p_type);
        if (count)
        {
            std::memcpy(value.data_ptr<T>(), p_data, count * sizeof(T));
        }
        return owned(std::move(value));
    }
} // namespace

extern "C"
{
torchfea_status torchfea_create_Tensor(const double *p_data, const size_t p_count, const int64_t *p_shape,
                                       const size_t p_rank, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return copy_tensor(p_data, p_count, p_shape, p_rank, torch::kDouble); });
}

torchfea_status torchfea_function_Tensor_get_shape(const torchfea_handle_tensor *p_tensor, const int64_t **p_out_shape,
                                                   size_t *p_out_rank)
{
    return invoke_api(
        [&]
        {
            if (p_out_shape)
            {
                *p_out_shape = nullptr;
            }
            if (p_out_rank)
            {
                *p_out_rank = 0;
            }
            require(p_out_shape && p_out_rank, "Missing tensor shape outputs.");
            const auto &value = tensor(p_tensor);
            *p_out_rank = value.dim();
            *p_out_shape = value.dim() ? value.sizes().data() : nullptr;
        });
}

torchfea_status torchfea_function_Tensor_copy_to_cpu(const torchfea_handle_tensor *p_tensor, double *p_out_data,
                                                     const size_t p_capacity)
{
    return invoke_api(
        [&]
        {
            const auto &value = tensor(p_tensor);
            const auto count = static_cast<size_t>(value.numel());
            require(p_capacity >= count && (p_out_data || !count), "Insufficient tensor output capacity.");
            if (count)
            {
                const auto cpu = value.detach().to(torch::kCPU, torch::kDouble).contiguous();
                std::memcpy(p_out_data, cpu.data_ptr<double>(), count * sizeof(double));
            }
        });
}

torchfea_status torchfea_function_Tensor_select(const torchfea_handle_tensor *p_tensor, const int64_t p_dim,
                                                const int64_t p_index, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).select(p_dim, p_index)); });
}

torchfea_status torchfea_function_Tensor_sum(const torchfea_handle_tensor *p_tensor,
                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).sum()); });
}

torchfea_status torchfea_function_Tensor_square(const torchfea_handle_tensor *p_tensor,
                                                torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).square()); });
}

torchfea_status torchfea_function_Tensor_add(const torchfea_handle_tensor *p_tensor,
                                             const torchfea_handle_tensor *p_other,
                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).add(tensor(p_other))); });
}

torchfea_status torchfea_function_Tensor_mul(const torchfea_handle_tensor *p_tensor,
                                             const torchfea_handle_tensor *p_other,
                                             torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).mul(tensor(p_other))); });
}

torchfea_status torchfea_function_Tensor_from_aten(void *p_aten, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      auto *source = static_cast<torch::Tensor *>(p_aten);
                      auto *result = owned(required(source));
                      delete source;
                      return result;
                  });
}

torchfea_status torchfea_function_Tensor_to_aten(const torchfea_handle_tensor *p_tensor, void **p_out_aten)
{
    return output(p_out_aten, [&] { return new torch::Tensor(tensor(p_tensor)); });
}

torchfea_status torchfea_function_Tensor_to(const torchfea_handle_tensor *p_tensor, const char *p_device,
                                            torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor, [&]
        { return owned(tensor(p_tensor).to(p_device ? torch::Device(name(p_device)) : torch::Device(torch::kCPU))); });
}

torchfea_status torchfea_function_Tensor_slice(const torchfea_handle_tensor *p_tensor, const int64_t p_dim,
                                               const int64_t p_start, const int64_t p_end,
                                               torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).slice(p_dim, p_start, p_end)); });
}

torchfea_status torchfea_function_Tensor_reshape(const torchfea_handle_tensor *p_tensor, const int64_t *p_shape,
                                                 const size_t p_rank, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(tensor(p_tensor).reshape(indices(p_shape, p_rank))); });
}

torchfea_status torchfea_function_Tensor_copy_indices_to_cpu(const torchfea_handle_tensor *p_tensor,
                                                             int64_t *p_destination, const size_t p_capacity)
{
    return invoke_api(
        [&]
        {
            const auto &value = tensor(p_tensor);
            require(value.scalar_type() == torch::kLong, "Expected int64 indices.");
            const auto count = static_cast<size_t>(value.numel());
            require(p_capacity >= count && (p_destination || !count), "Insufficient index output capacity.");
            if (count)
            {
                const auto cpu = value.cpu().contiguous();
                std::memcpy(p_destination, cpu.data_ptr<int64_t>(), count * sizeof(int64_t));
            }
        });
}

torchfea_status torchfea_function_Tensor_from_indices(const int64_t *p_data, const size_t p_count,
                                                      const int64_t *p_shape, const size_t p_rank,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return copy_tensor(p_data, p_count, p_shape, p_rank, torch::kLong); });
}

torchfea_status torchfea_function_Tensor_get_numel(const torchfea_handle_tensor *p_tensor, size_t *p_out_count)
{
    return output(p_out_count, [&] { return static_cast<size_t>(tensor(p_tensor).numel()); });
}

torchfea_status torchfea_function_Tensor_get_requires_grad(const torchfea_handle_tensor *p_tensor,
                                                           int32_t *p_out_enabled)
{
    return output(p_out_enabled, [&] { return tensor(p_tensor).requires_grad(); });
}

void torchfea_destroy_Tensor(torchfea_handle_tensor *p_handle)
{
    delete p_handle;
}

void torchfea_destroy_AtenTensor(void *p_handle)
{
    delete static_cast<torch::Tensor *>(p_handle);
}
} // extern "C"
