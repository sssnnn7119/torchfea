#pragma once

#include "detail/handle.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace torchfea::api
{
    /// Owning at::Tensor pointer for exchange with a matching LibTorch ABI.
    using AtenTensor = std::unique_ptr<void, decltype(&torchfea_destroy_AtenTensor)>;

    /// Move-only tensor handle. Tensor operations retain the native autograd graph.
    class Tensor
    {
    public:
        /// Adopt an owned C tensor, including an absent optional result.
        /// @param[in] p_owned Owned tensor handle or null.
        explicit Tensor(torchfea_handle_tensor *p_owned) noexcept : m_handle(p_owned, Deleter{}) {}

        /// Copy row-major float64 values into a CPU tensor.
        /// @param[in] p_data Values in contiguous order.
        /// @param[in] p_shape Dimensions whose product equals the number of values.
        Tensor(std::span<const double> p_data, std::span<const std::int64_t> p_shape)
            : Tensor(detail::output<torchfea_handle_tensor *>(torchfea_create_Tensor, p_data.data(), p_data.size(),
                                                              p_shape.data(), p_shape.size()))
        {
        }

        /// Copy contiguous values with an inline shape.
        /// @param[in] p_data Row-major float64 values.
        /// @param[in] p_shape Dimensions, empty for a scalar.
        Tensor(std::span<const double> p_data, std::initializer_list<std::int64_t> p_shape)
            : Tensor(p_data, std::span(p_shape))
        {
        }

        /// Create a CPU tensor from literal values.
        /// @param[in] p_data Row-major float64 values.
        /// @param[in] p_shape Dimensions, empty for a scalar.
        Tensor(std::initializer_list<double> p_data, std::initializer_list<std::int64_t> p_shape)
            : Tensor(std::span(p_data), std::span(p_shape))
        {
        }

        /// Inspect the native tensor without transferring ownership.
        /// @return Handle valid within its owner's lifetime or callback scope.
        [[nodiscard]] const torchfea_handle_tensor *get() const noexcept { return this->m_handle.get(); }

        /// Test whether the tensor has a handle.
        /// @return False for absent, released or moved-from tensors.
        [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(this->m_handle); }

        /// Transfer an owned tensor to a C caller.
        /// @return Handle to destroy or transfer. Borrowed tensors throw std::logic_error.
        [[nodiscard]] torchfea_handle_tensor *release()
        {
            if (this->m_handle.get_deleter().m_borrowed)
            {
                throw std::logic_error("Cannot transfer ownership of a borrowed tensor");
            }
            return this->m_handle.release();
        }

        /// Access an input tensor only for the duration of its callback.
        /// @param[in] p_view Borrowed tensor supplied by the C API.
        /// @return Non-owning read-only tensor.
        [[nodiscard]] static Tensor borrow(const torchfea_handle_tensor *p_view) noexcept
        {
            Tensor view(const_cast<torchfea_handle_tensor *>(p_view));
            view.m_handle.get_deleter().m_borrowed = true;
            return view;
        }

        /// Create a zero-dimensional CPU tensor.
        /// @param[in] p_value Float64 scalar.
        /// @return Owned scalar tensor.
        [[nodiscard]] static Tensor scalar(double p_value) { return Tensor({p_value}, {}); }

        /// Copy row-major int64 indices into a CPU tensor.
        /// @param[in] p_data Contiguous integer values.
        /// @param[in] p_shape Dimensions whose product equals the number of indices.
        /// @return Owned int64 tensor.
        [[nodiscard]] static Tensor from_indices(std::span<const std::int64_t> p_data,
                                                 std::span<const std::int64_t> p_shape)
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_from_indices, p_data.data(),
                                                                   p_data.size(), p_shape.data(), p_shape.size()));
        }

        /// Copy contiguous indices with an inline shape.
        /// @param[in] p_data Row-major int64 indices.
        /// @param[in] p_shape Dimensions, empty for a scalar.
        /// @return Owned int64 tensor.
        [[nodiscard]] static Tensor from_indices(std::span<const std::int64_t> p_data,
                                                 std::initializer_list<std::int64_t> p_shape)
        {
            return from_indices(p_data, std::span(p_shape));
        }

        /// Construct an index tensor from literal values.
        /// @param[in] p_data Row-major int64 indices.
        /// @param[in] p_shape Dimensions, empty for a scalar.
        /// @return Owned int64 tensor.
        [[nodiscard]] static Tensor from_indices(std::initializer_list<std::int64_t> p_data,
                                                 std::initializer_list<std::int64_t> p_shape)
        {
            return from_indices(std::span(p_data), std::span(p_shape));
        }

        /// Import an owning at::Tensor pointer from the same LibTorch ABI.
        /// @param[in] p_aten Heap-allocated at::Tensor object consumed only on success. Never pass data_ptr().
        /// @return Owned tensor retaining the original storage and graph.
        [[nodiscard]] static Tensor from_aten(void *p_aten)
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_from_aten, p_aten));
        }

        /// Reimport an exported LibTorch tensor.
        /// @param[in,out] p_aten Owning pointer cleared on success and preserved on error.
        /// @return Owned tensor retaining the original storage and graph.
        [[nodiscard]] static Tensor from_aten(AtenTensor &&p_aten)
        {
            auto result = from_aten(p_aten.get());
            (void)p_aten.release();
            return result;
        }

        /// Share the tensor with a caller using the same LibTorch ABI.
        /// @return Owned at::Tensor pointer sharing the native storage and graph.
        [[nodiscard]] AtenTensor to_aten() const
        {
            return AtenTensor(detail::output<void *>(torchfea_function_Tensor_to_aten, this->get()),
                              torchfea_destroy_AtenTensor);
        }

        /// Read the lengths of all axes.
        /// @return Independent dimensions, empty for a scalar.
        [[nodiscard]] std::vector<std::int64_t> shape() const
        {
            const std::int64_t *shape = nullptr;
            std::size_t rank = 0;
            detail::check(torchfea_function_Tensor_get_shape(this->get(), &shape, &rank));
            if (!rank)
            {
                return {};
            }
            return {shape, shape + rank};
        }

        /// Count entries across all dimensions.
        /// @return Number of scalar values.
        [[nodiscard]] std::size_t numel() const
        {
            return detail::output<std::size_t>(torchfea_function_Tensor_get_numel, this->get());
        }

        /// Inspect gradient tracking.
        /// @return True if the tensor participates in gradient recording.
        [[nodiscard]] bool requires_grad() const
        {
            return detail::output<std::int32_t>(torchfea_function_Tensor_get_requires_grad, this->get()) != 0;
        }

        /// Copy detached values into a preallocated CPU buffer.
        /// @param[out] p_destination Space for at least numel() doubles in row-major order.
        void copy_to_cpu(std::span<double> p_destination) const
        {
            detail::check(
                torchfea_function_Tensor_copy_to_cpu(this->get(), p_destination.data(), p_destination.size()));
        }

        /// Copy detached values to the CPU.
        /// @return Contiguous row-major float64 values.
        [[nodiscard]] std::vector<double> copy_to_cpu() const
        {
            std::vector<double> values(this->numel());
            this->copy_to_cpu(values);
            return values;
        }

        /// Copy int64 indices into a preallocated CPU buffer.
        /// @param[out] p_destination Space for at least numel() indices in row-major order.
        void copy_indices_to_cpu(std::span<std::int64_t> p_destination) const
        {
            detail::check(
                torchfea_function_Tensor_copy_indices_to_cpu(this->get(), p_destination.data(), p_destination.size()));
        }

        /// Copy int64 indices to the CPU.
        /// @return Contiguous row-major indices.
        [[nodiscard]] std::vector<std::int64_t> copy_indices_to_cpu() const
        {
            std::vector<std::int64_t> indices(this->numel());
            this->copy_indices_to_cpu(indices);
            return indices;
        }

        /// Transfer a tensor while preserving its gradient history.
        /// @param[in] p_device Device name such as "cpu" or "cuda:0".
        /// @return Tensor on the requested device.
        [[nodiscard]] Tensor to(const std::string &p_device) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_to, this->get(), p_device.c_str()));
        }

        /// Select a single index along one dimension.
        /// @param[in] p_dim Axis to remove.
        /// @param[in] p_index Zero-based position in the selected axis.
        /// @return Tensor with one fewer dimension.
        [[nodiscard]] Tensor select(std::int64_t p_dim, std::int64_t p_index) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_select, this->get(), p_dim, p_index));
        }

        /// Slice an axis with unit stride.
        /// @param[in] p_dim Axis to slice.
        /// @param[in] p_start Inclusive start.
        /// @param[in] p_end Exclusive end.
        /// @return Tensor restricted to the selected interval.
        [[nodiscard]] Tensor slice(std::int64_t p_dim, std::int64_t p_start, std::int64_t p_end) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_slice, this->get(), p_dim,
                                                                   p_start, p_end));
        }

        /// Change dimensions while preserving the graph.
        /// @param[in] p_shape New dimensions, with at most one inferred value of -1.
        /// @return Tensor with the requested shape.
        [[nodiscard]] Tensor reshape(std::span<const std::int64_t> p_shape) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_reshape, this->get(),
                                                                   p_shape.data(), p_shape.size()));
        }

        /// Change dimensions using an inline shape.
        /// @param[in] p_shape New dimensions, with at most one inferred value of -1.
        /// @return Tensor with the requested shape.
        [[nodiscard]] Tensor reshape(std::initializer_list<std::int64_t> p_shape) const
        {
            return this->reshape(std::span(p_shape));
        }

        /// Sum all entries.
        /// @return Zero-dimensional tensor on the current device.
        [[nodiscard]] Tensor sum() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_sum, this->get()));
        }

        /// Square each entry.
        /// @return Elementwise squares with the same shape.
        [[nodiscard]] Tensor square() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_square, this->get()));
        }

        /// Add two tensors with broadcasting.
        /// @param[in] p_other Right-hand operand.
        /// @return Elementwise sum.
        [[nodiscard]] Tensor operator+(const Tensor &p_other) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_add, this->get(), p_other.get()));
        }

        /// Multiply two tensors with broadcasting.
        /// @param[in] p_other Right-hand operand.
        /// @return Elementwise product.
        [[nodiscard]] Tensor operator*(const Tensor &p_other) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Tensor_mul, this->get(), p_other.get()));
        }

    private:
        /// A callback's input tensor remains owned by the native kernel.
        struct Deleter
        {
            bool m_borrowed = false; ///< Skip destruction for callback inputs.

            /// Release a tensor only when this handle owns it.
            /// @param[in] p_tensor Live tensor handle.
            void operator()(torchfea_handle_tensor *p_tensor) const noexcept
            {
                if (!this->m_borrowed)
                {
                    torchfea_destroy_Tensor(p_tensor);
                }
            }
        };
        std::unique_ptr<torchfea_handle_tensor, Deleter> m_handle; ///< Tensor and its ownership policy.
    };
}
