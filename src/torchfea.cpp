#include "torchfea.h"

#include "detail/model_types.h"
#include "converters/inp.h"
#include "model/elements/dimension3/surfaces/t3.h"
#include "model/elements/dimension3/surfaces/t6.h"
#include "model/elements/dimension3/surfaces/q4.h"
#include "model/elements/dimension3/surfaces/q8.h"

#include <c10/util/ScopeExit.h>
#include <ATen/Parallel.h>
#include <torch/autograd.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

/// Owns a checked polymorphic model reference across the C ABI.
struct torchfea_handle_model
{
    std::shared_ptr<torchfea::Serializable> m_value;  ///< Shared native model object.
    bool m_owned = true;  ///< False for a synchronous callback's borrowed wrapper.
};
/// Owns a live Tensor handle without copying its storage or autograd history.
struct torchfea_handle_tensor
{
    torch::Tensor m_value;  ///< Live Tensor retaining storage and graph references.
    bool m_owned = true;    ///< False for a synchronous callback's borrowed wrapper.
};
/// Owns a static result reference across the C ABI.
struct torchfea_handle_static_result
{
    std::shared_ptr<torchfea::StaticResult> m_value;  ///< Shared equilibrium result.
    bool m_owned = true;  ///< False for a synchronous callback's borrowed wrapper.
};
/// Owns a sparse solver reference across the C ABI.
struct torchfea_handle_sparse_solver
{
    std::shared_ptr<torchfea::SparseSolver> m_value;  ///< Retained matrix and factors.
    bool m_owned = true;                              ///< True for caller-owned wrappers.
};
/// Owns an INP format model across the C ABI.
struct torchfea_handle_fea_inp
{
    std::shared_ptr<torchfea::inp::FeaInp> m_value;  ///< Retained format model.
    bool m_owned = true;                              ///< True for caller-owned wrappers.
};
/// Owns a surface reference across the C ABI.
struct torchfea_handle_base_surface
{
    std::shared_ptr<torchfea::BaseSurface> m_value;  ///< Retained interpolation block.
    bool m_owned = true;                             ///< True for caller-owned wrappers.
};

namespace torchfea::detail
{
    /// Provides allocation-free per-thread error storage for the C runtime boundary.
    class Runtime
    {
    public:
        /// Returns the last error on this thread, valid until the next C API call.
        ///
        /// @return Borrowed UTF-8 diagnostic, empty after a successful call.
        static const char *get_last_error() noexcept
        {
            return m_error.data();
        }
        /// Replaces this thread's error text, truncating to the fixed buffer capacity.
        ///
        /// @param[in] p_message Error message, or NULL to clear the diagnostic.
        static void set_error(const char *p_message) noexcept
        {
            m_error.fill(0);
            if (p_message)
            {
                std::strncpy(m_error.data(), p_message, m_error.size() - 1);
            }
        }

    private:
        /// Error buffer for the current thread; writing diagnostics never allocates.
        static thread_local std::array<char, 4096> m_error;
    };
    thread_local std::array<char, 4096> Runtime::m_error{};
}  // namespace torchfea::detail

namespace
{
    /// Carries an explicit C status through native adapter helpers.
    class ApiError : public std::runtime_error
    {
    public:
        /// Stores a boundary status and explanatory message.
        ///
        /// @param[in] p_status C error status.
        /// @param[in] p_message UTF-8 error description.
        ApiError(const torchfea_status p_status, const char *p_message)
            : std::runtime_error(p_message), m_status(p_status)
        {
        }
        /// Returns the C status associated with this failure.
        ///
        /// @return Stored C error status.
        torchfea_status status() const noexcept
        {
            return this->m_status;
        }

    private:
        const torchfea_status m_status;  ///< Status reported to the C caller.
    };

    /// Translates all native exceptions at a C entry point.
    ///
    /// @tparam F Callable type.
    /// @param[in] p_function Operation executed with gradient recording enabled.
    /// @return C success or translated failure status.
    template <class F>
    torchfea_status guard(const F &p_function) noexcept
    {
        torchfea::detail::Runtime::set_error(nullptr);
        try
        {
            torch::AutoGradMode enable_grad(true);
            p_function();
            torchfea::detail::Runtime::set_error(nullptr);
            return TORCHFEA_OK;
        }
        catch (const ApiError &error)
        {
            torchfea::detail::Runtime::set_error(error.what());
            return error.status();
        }
        catch (const std::bad_alloc &error)
        {
            torchfea::detail::Runtime::set_error(error.what());
            return TORCHFEA_OUT_OF_MEMORY;
        }
        catch (const std::out_of_range &error)
        {
            torchfea::detail::Runtime::set_error(error.what());
            return TORCHFEA_NOT_FOUND;
        }
        catch (const std::invalid_argument &error)
        {
            torchfea::detail::Runtime::set_error(error.what());
            return TORCHFEA_INVALID_ARGUMENT;
        }
        catch (const std::exception &error)
        {
            torchfea::detail::Runtime::set_error(error.what());
            return TORCHFEA_RUNTIME_ERROR;
        }
        catch (...)
        {
            torchfea::detail::Runtime::set_error("Unknown native exception.");
            return TORCHFEA_RUNTIME_ERROR;
        }
    }

    /// Requires a caller pointer to be non-NULL.
    ///
    /// @tparam T Pointee type.
    /// @param[in] p_pointer Borrowed pointer to validate.
    /// @return Checked pointer.
    template <class T>
    T *required(T *p_pointer)
    {
        if (!p_pointer)
        {
            throw std::invalid_argument("A required C API pointer is NULL.");
        }
        return p_pointer;
    }

    /// Resets a caller-owned output to its zero value before validation.
    ///
    /// @tparam T Output type.
    /// @param[out] p_output Optional output slot.
    template <class T>
    void reset(T *p_output) noexcept
    {
        if (p_output)
        {
            *p_output = T{};
        }
    }

    /// Obtains a checked model reference of the requested native type.
    ///
    /// @tparam T Required model base or concrete type.
    /// @param[in] p_object Borrowed live model wrapper.
    /// @return Retained typed model reference.
    template <class T>
    std::shared_ptr<T> object(const torchfea_handle_serializable *p_object)
    {
        const auto value = std::dynamic_pointer_cast<T>(required(p_object)->m_value);
        if (!value)
        {
            throw std::invalid_argument("The model handle has the wrong native type.");
        }
        return value;
    }

    /// Obtains the payload of a required live wrapper.
    ///
    /// @tparam T Wrapper type.
    /// @param[in] p_handle Borrowed wrapper.
    /// @return Borrowed payload with the same lifetime as p_handle.
    template <class T>
    const auto &value(const T *p_handle)
    {
        return required(p_handle)->m_value;
    }

    /// Obtains a required live Tensor.
    ///
    /// @param[in] p_tensor Borrowed defined Tensor wrapper.
    /// @return Live Tensor sharing storage and history.
    const torch::Tensor &tensor(const torchfea_handle_tensor *p_tensor)
    {
        const auto &result = value(p_tensor);
        if (!result.defined())
        {
            throw std::invalid_argument("An undefined Tensor was supplied.");
        }
        return result;
    }

    /// Maps an optional Tensor wrapper to the native undefined sentinel.
    ///
    /// @param[in] p_tensor Optional borrowed Tensor wrapper.
    /// @return Live Tensor or an undefined Tensor for NULL.
    torch::Tensor optional_tensor(const torchfea_handle_tensor *p_tensor)
    {
        return p_tensor ? tensor(p_tensor) : torch::Tensor{};
    }

    /// Releases one owned wrapper, allowing NULL and rejecting callback wrappers.
    ///
    /// @tparam T Wrapper type.
    /// @param[in,out] p_handle Owned wrapper invalidated on success.
    template <class T>
    void destroy(T *p_handle)
    {
        if (p_handle && !p_handle->m_owned)
        {
            throw std::invalid_argument("Cannot destroy a borrowed callback handle; retain it first.");
        }
        delete p_handle;
    }

    /// Copies a counted C array, avoiding pointer arithmetic for an empty array.
    ///
    /// @tparam T Array element type.
    /// @param[in] p_values Borrowed array, NULL only if p_count is zero.
    /// @param[in] p_count Number of elements.
    /// @return Independent C++ array.
    template <class T>
    std::vector<T> array(const T *p_values, const size_t p_count)
    {
        if (!p_count)
        {
            return {};
        }
        required(p_values);
        return {p_values, p_values + p_count};
    }

    /// Copies required UTF-8 strings from a C array.
    ///
    /// @param[in] p_names Borrowed string array, NULL only for an empty list.
    /// @param[in] p_count Number of names.
    /// @return Names in the supplied order.
    std::vector<std::string> names(const char *const *p_names, const size_t p_count)
    {
        std::vector<std::string> result;
        for (const auto name : array(p_names, p_count))
        {
            result.emplace_back(required(name));
        }
        return result;
    }

    /// Copies a string or reports its required capacity including the terminator.
    ///
    /// @param[in] p_text UTF-8 string to copy.
    /// @param[out] p_buffer Caller buffer, NULL for a size query.
    /// @param[in] p_capacity Buffer size in bytes; must be zero for a NULL buffer.
    /// @param[out] p_required Required byte count, including the terminator.
    void copy_string(const std::string &p_text, char *p_buffer, const size_t p_capacity, size_t *p_required)
    {
        *required(p_required) = p_text.size() + 1;
        if (!p_buffer && !p_capacity)
        {
            return;
        }
        required(p_buffer);
        if (p_capacity < p_text.size() + 1)
        {
            if (p_capacity)
            {
                p_buffer[0] = '\0';
            }
            throw ApiError(TORCHFEA_BUFFER_TOO_SMALL, "The string buffer is too small.");
        }
        std::memcpy(p_buffer, p_text.c_str(), p_text.size() + 1);
    }

    /// Maps the public numeric dtype enum to a LibTorch scalar type.
    ///
    /// @param[in] p_dtype Public dtype.
    /// @return Corresponding scalar type.
    at::ScalarType dtype(const torchfea_dtype p_dtype)
    {
        switch (p_dtype)
        {
            case TORCHFEA_FLOAT64:
                return at::kDouble;
            case TORCHFEA_FLOAT32:
                return at::kFloat;
            case TORCHFEA_INT64:
                return at::kLong;
            case TORCHFEA_INT32:
                return at::kInt;
            case TORCHFEA_BOOL:
                return at::kBool;
            default:
                throw std::invalid_argument("Unknown Tensor dtype.");
        }
    }

    /// Maps a supported LibTorch scalar type to the C enum.
    ///
    /// @param[in] p_dtype Native scalar type.
    /// @return Public dtype, or an explicit unsupported error.
    torchfea_dtype public_dtype(const at::ScalarType p_dtype)
    {
        switch (p_dtype)
        {
            case at::kDouble:
                return TORCHFEA_FLOAT64;
            case at::kFloat:
                return TORCHFEA_FLOAT32;
            case at::kLong:
                return TORCHFEA_INT64;
            case at::kInt:
                return TORCHFEA_INT32;
            case at::kBool:
                return TORCHFEA_BOOL;
            default:
                throw ApiError(TORCHFEA_UNSUPPORTED, "Unsupported buffer dtype.");
        }
    }

    /// Parses a portable device string.
    ///
    /// @param[in] p_device UTF-8 device name; NULL selects CPU.
    /// @return Checked LibTorch device.
    torch::Device device(const char *p_device)
    {
        return torch::Device(p_device ? p_device : "cpu");
    }

    /// Publishes three Tensor outputs only after every allocation succeeds.
    ///
    /// @param[in] p_values Three live response tensors.
    /// @param[out] p_first Required first output.
    /// @param[out] p_second Required second output.
    /// @param[out] p_third Required third output.
    void tensors3(const std::array<torch::Tensor, 3> &p_values,
                  torchfea_handle_tensor **p_first,
                  torchfea_handle_tensor **p_second,
                  torchfea_handle_tensor **p_third)
    {
        required(p_first);
        required(p_second);
        required(p_third);
        auto first = std::make_unique<torchfea_handle_tensor>(p_values[0]);
        auto second = std::make_unique<torchfea_handle_tensor>(p_values[1]);
        auto third = std::make_unique<torchfea_handle_tensor>(p_values[2]);
        *p_first = first.release();
        *p_second = second.release();
        *p_third = third.release();
    }

    /// Converts a callback status into a native adapter exception without losing its diagnostic.
    ///
    /// @param[in] p_status Callback status.
    void check_callback(const torchfea_status p_status)
    {
        if (p_status != TORCHFEA_OK)
        {
            const auto message = std::string(torchfea::detail::Runtime::get_last_error());
            throw ApiError(TORCHFEA_CALLBACK_ERROR,
                           message.empty() ? "A sensitivity callback failed." : message.c_str());
        }
    }
}  // namespace

const char *torchfea_function_Runtime_get_last_error()
{
    return torchfea::detail::Runtime::get_last_error();
}

torchfea_status torchfea_function_Runtime_set_default_dtype(const torchfea_dtype p_dtype)
{
    return guard(
        [&]
        {
            if (p_dtype != TORCHFEA_FLOAT64 && p_dtype != TORCHFEA_FLOAT32)
            {
                throw std::invalid_argument("The default dtype must be floating point.");
            }
            c10::set_default_dtype(c10::scalarTypeToTypeMeta(dtype(p_dtype)));
        });
}

torchfea_status torchfea_function_Runtime_set_num_threads(const int p_thread_count)
{
    return guard(
        [&]
        {
            if (p_thread_count < 1)
            {
                throw std::invalid_argument("Thread count must be positive.");
            }
            at::set_num_threads(p_thread_count);
        });
}

torchfea_status torchfea_destroy_serializable(torchfea_handle_serializable *p_handle)
{
    return guard(
        [&]
        {
            destroy(p_handle);
        });
}

torchfea_status torchfea_function_Serializable_retain(const torchfea_handle_serializable *p_handle,
                                                      torchfea_handle_serializable **p_out_handle)
{
    reset(p_out_handle);
    return guard(
        [&]
        {
            required(p_out_handle);
            *required(p_out_handle) = new torchfea_handle_serializable{value(p_handle)};
        });
}

torchfea_status torchfea_destroy_tensor(torchfea_handle_tensor *p_handle)
{
    return guard(
        [&]
        {
            destroy(p_handle);
        });
}

torchfea_status torchfea_function_Tensor_retain(const torchfea_handle_tensor *p_handle,
                                                torchfea_handle_tensor **p_out_handle)
{
    reset(p_out_handle);
    return guard(
        [&]
        {
            required(p_out_handle);
            *required(p_out_handle) = new torchfea_handle_tensor{value(p_handle)};
        });
}

torchfea_status torchfea_destroy_static_result(torchfea_handle_static_result *p_handle)
{
    return guard(
        [&]
        {
            destroy(p_handle);
        });
}

torchfea_status torchfea_function_StaticResult_retain(const torchfea_handle_static_result *p_handle,
                                                      torchfea_handle_static_result **p_out_handle)
{
    reset(p_out_handle);
    return guard(
        [&]
        {
            required(p_out_handle);
            *required(p_out_handle) = new torchfea_handle_static_result{value(p_handle)};
        });
}

torchfea_status torchfea_destroy_sparse_solver(torchfea_handle_sparse_solver *p_handle)
{
    return guard(
        [&]
        {
            destroy(p_handle);
        });
}

torchfea_status torchfea_function_SparseSolver_retain(const torchfea_handle_sparse_solver *p_handle,
                                                      torchfea_handle_sparse_solver **p_out_handle)
{
    reset(p_out_handle);
    return guard(
        [&]
        {
            required(p_out_handle);
            *required(p_out_handle) = new torchfea_handle_sparse_solver{value(p_handle)};
        });
}

torchfea_status torchfea_destroy_fea_inp(torchfea_handle_fea_inp *p_handle)
{
    return guard(
        [&]
        {
            destroy(p_handle);
        });
}

torchfea_status torchfea_function_FeaInp_retain(const torchfea_handle_fea_inp *p_handle,
                                                 torchfea_handle_fea_inp **p_out_handle)
{
    reset(p_out_handle);
    return guard(
        [&]
        {
            required(p_out_handle);
            *required(p_out_handle) = new torchfea_handle_fea_inp{value(p_handle)};
        });
}

torchfea_status torchfea_destroy_base_surface(torchfea_handle_base_surface *p_handle)
{
    return guard(
        [&]
        {
            destroy(p_handle);
        });
}

torchfea_status torchfea_function_BaseSurface_retain(const torchfea_handle_base_surface *p_handle,
                                                     torchfea_handle_base_surface **p_out_handle)
{
    reset(p_out_handle);
    return guard(
        [&]
        {
            required(p_out_handle);
            *required(p_out_handle) = new torchfea_handle_base_surface{value(p_handle)};
        });
}

torchfea_status torchfea_function_Tensor_from_libtorch(const void *p_tensor,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            const auto &native = *static_cast<const torch::Tensor *>(required(p_tensor));
            if (!native.defined())
            {
                throw std::invalid_argument("Cannot import an undefined Tensor.");
            }
            *required(p_out_tensor) = new torchfea_handle_tensor{native};
        });
}

torchfea_status torchfea_function_Tensor_to_libtorch(const torchfea_handle_tensor *p_tensor,
                                                     void *p_destination)
{
    return guard(
        [&]
        {
            *static_cast<torch::Tensor *>(required(p_destination)) = tensor(p_tensor);
        });
}

torchfea_status torchfea_function_Tensor_from_tensor_impl(const void *p_impl,
                                                         torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            auto *impl = static_cast<c10::TensorImpl *>(const_cast<void *>(required(p_impl)));
            auto retained = c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>::reclaim_copy(impl);
            *p_out_tensor = new torchfea_handle_tensor{torch::Tensor::wrap_tensor_impl(std::move(retained))};
        });
}

torchfea_status torchfea_function_Tensor_get_tensor_impl(const torchfea_handle_tensor *p_tensor,
                                                        void **p_out_impl)
{
    reset(p_out_impl);
    return guard(
        [&]
        {
            *required(p_out_impl) = tensor(p_tensor).unsafeGetTensorImpl();
        });
}

torchfea_status torchfea_function_Serializable_from_native(const void *p_object,
                                                           torchfea_handle_serializable **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            const auto &native =
                *static_cast<const std::shared_ptr<torchfea::Serializable> *>(required(p_object));
            if (!native)
            {
                throw std::invalid_argument("The native shared object is empty.");
            }
            *required(p_out_object) = new torchfea_handle_serializable{native};
        });
}

torchfea_status torchfea_function_Serializable_to_native(const torchfea_handle_serializable *p_object,
                                                         void *p_destination)
{
    return guard(
        [&]
        {
            *static_cast<std::shared_ptr<torchfea::Serializable> *>(required(p_destination)) =
                object<torchfea::Serializable>(p_object);
        });
}

torchfea_status torchfea_function_Serializable_get_class_name(const torchfea_handle_serializable *p_object,
                                                              char *p_buffer,
                                                              const size_t p_capacity,
                                                              size_t *p_required)
{
    return guard(
        [&]
        {
            copy_string(
                object<torchfea::Serializable>(p_object)->_get_obj_name(), p_buffer, p_capacity, p_required);
        });
}

torchfea_status torchfea_create_tensor(const void *p_data,
                                       const size_t p_byte_count,
                                       const int64_t *p_shape,
                                       const size_t p_rank,
                                       const torchfea_dtype p_dtype,
                                       const char *p_device,
                                       const int p_requires_grad,
                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            const auto dimensions = array(p_shape, p_rank);
            size_t count = 1;
            for (const auto dimension : dimensions)
            {
                if (dimension < 0 || (dimension && count > std::numeric_limits<size_t>::max() /
                                                               static_cast<size_t>(dimension)))
                {
                    throw std::invalid_argument("Invalid or overflowing Tensor shape.");
                }
                count *= static_cast<size_t>(dimension);
            }
            const auto scalar = dtype(p_dtype);
            const auto width = c10::elementSize(scalar);
            if (count > std::numeric_limits<size_t>::max() / width || p_byte_count != count * width)
            {
                throw std::invalid_argument("Tensor buffer size does not match shape and dtype.");
            }
            if (count)
            {
                required(p_data);
            }
            auto result = torch::empty(dimensions, torch::TensorOptions().dtype(scalar).device(torch::kCPU));
            if (p_byte_count)
            {
                std::memcpy(result.mutable_data_ptr(), p_data, p_byte_count);
            }
            result = result.to(device(p_device));
            result.requires_grad_(p_requires_grad != 0);
            *required(p_out_tensor) = new torchfea_handle_tensor{std::move(result)};
        });
}

torchfea_status torchfea_function_Tensor_get_metadata(const torchfea_handle_tensor *p_tensor,
                                                      torchfea_dtype *p_out_dtype,
                                                      size_t *p_out_rank,
                                                      size_t *p_out_byte_count)
{
    reset(p_out_dtype);
    reset(p_out_rank);
    reset(p_out_byte_count);
    return guard(
        [&]
        {
            required(p_out_dtype);
            required(p_out_rank);
            required(p_out_byte_count);
            required(p_out_dtype);
            required(p_out_rank);
            required(p_out_byte_count);
            const auto &native = tensor(p_tensor);
            const auto scalar = public_dtype(native.scalar_type());
            *p_out_dtype = scalar;
            *p_out_rank = native.dim();
            *p_out_byte_count = native.numel() * native.element_size();
        });
}

torchfea_status torchfea_function_Tensor_copy_shape(const torchfea_handle_tensor *p_tensor,
                                                    int64_t *p_shape,
                                                    const size_t p_capacity)
{
    return guard(
        [&]
        {
            const auto &native = tensor(p_tensor);
            if (p_capacity < static_cast<size_t>(native.dim()))
            {
                throw ApiError(TORCHFEA_BUFFER_TOO_SMALL, "Shape buffer is too small.");
            }
            if (native.dim())
            {
                required(p_shape);
                std::copy(native.sizes().begin(), native.sizes().end(), p_shape);
            }
        });
}

torchfea_status torchfea_function_Tensor_copy_data(const torchfea_handle_tensor *p_tensor,
                                                   void *p_data,
                                                   const size_t p_byte_count)
{
    return guard(
        [&]
        {
            const auto native = tensor(p_tensor).detach().to(torch::kCPU).contiguous();
            const auto bytes = native.numel() * native.element_size();
            if (p_byte_count < bytes)
            {
                throw ApiError(TORCHFEA_BUFFER_TOO_SMALL, "Tensor data buffer is too small.");
            }
            if (bytes)
            {
                std::memcpy(required(p_data), native.const_data_ptr(), bytes);
            }
        });
}

torchfea_status torchfea_function_Tensor_get_device(const torchfea_handle_tensor *p_tensor,
                                                    char *p_buffer,
                                                    const size_t p_capacity,
                                                    size_t *p_required)
{
    return guard(
        [&]
        {
            copy_string(tensor(p_tensor).device().str(), p_buffer, p_capacity, p_required);
        });
}

torchfea_status torchfea_function_Tensor_clone(const torchfea_handle_tensor *p_tensor,
                                               torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{tensor(p_tensor).clone()};
        });
}

torchfea_status torchfea_function_Tensor_detach(const torchfea_handle_tensor *p_tensor,
                                                torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{tensor(p_tensor).detach()};
        });
}

torchfea_status torchfea_function_Tensor_sum(const torchfea_handle_tensor *p_tensor,
                                             torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{tensor(p_tensor).sum()};
        });
}

torchfea_status torchfea_function_Tensor_to(const torchfea_handle_tensor *p_tensor,
                                            const char *p_device,
                                            const torchfea_dtype p_dtype,
                                            torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{tensor(p_tensor).to(device(p_device), dtype(p_dtype))};
        });
}

torchfea_status torchfea_function_Tensor_set_requires_grad(torchfea_handle_tensor *p_tensor,
                                                           const int p_requires_grad)
{
    return guard(
        [&]
        {
            tensor(p_tensor).requires_grad_(p_requires_grad != 0);
        });
}

torchfea_status torchfea_function_Tensor_add(const torchfea_handle_tensor *p_left,
                                             const torchfea_handle_tensor *p_right,
                                             torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{tensor(p_left) + tensor(p_right)};
        });
}

torchfea_status torchfea_function_Tensor_multiply(const torchfea_handle_tensor *p_left,
                                                  const torchfea_handle_tensor *p_right,
                                                  torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{tensor(p_left) * tensor(p_right)};
        });
}

torchfea_status torchfea_function_Tensor_subtract(const torchfea_handle_tensor *p_left,
                                                  const torchfea_handle_tensor *p_right,
                                                  torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{tensor(p_left) - tensor(p_right)};
        });
}

torchfea_status torchfea_function_Tensor_pow(const torchfea_handle_tensor *p_tensor,
                                             const double p_exponent,
                                             torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{tensor(p_tensor).pow(p_exponent)};
        });
}

torchfea_status torchfea_function_Tensor_reshape(const torchfea_handle_tensor *p_tensor,
                                                 const int64_t *p_shape,
                                                 const size_t p_rank,
                                                 torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{tensor(p_tensor).reshape(array(p_shape, p_rank))};
        });
}

torchfea_status torchfea_function_Tensor_select(const torchfea_handle_tensor *p_tensor,
                                                const int64_t p_dimension,
                                                const int64_t p_index,
                                                torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{tensor(p_tensor).select(p_dimension, p_index)};
        });
}

torchfea_status torchfea_function_Tensor_narrow(const torchfea_handle_tensor *p_tensor,
                                                const int64_t p_dimension,
                                                const int64_t p_start,
                                                const int64_t p_length,
                                                torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{tensor(p_tensor).narrow(p_dimension, p_start, p_length)};
        });
}

torchfea_status torchfea_function_Tensor_cat(const torchfea_handle_tensor *const *p_tensors,
                                             const size_t p_count,
                                             const int64_t p_dimension,
                                             torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            std::vector<torch::Tensor> inputs;
            for (const auto input : array(p_tensors, p_count))
            {
                inputs.push_back(tensor(input));
            }
            *required(p_out_tensor) = new torchfea_handle_tensor{torch::cat(inputs, p_dimension)};
        });
}

torchfea_status torchfea_function_Tensor_grad(const torchfea_handle_tensor *p_output,
                                              const torchfea_handle_tensor *p_input,
                                              const torchfea_handle_tensor *p_seed,
                                              const int p_retain_graph,
                                              const int p_create_graph,
                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            const auto &input = tensor(p_input);
            if (!input.requires_grad())
            {
                throw std::invalid_argument("The gradient input must require gradients.");
            }
            const auto gradient = torch::autograd::grad({tensor(p_output)},
                                                        {input},
                                                        {optional_tensor(p_seed)},
                                                        p_retain_graph != 0,
                                                        p_create_graph != 0,
                                                        true)[0];
            *required(p_out_tensor) =
                new torchfea_handle_tensor{gradient.defined() ? gradient : torch::zeros_like(input)};
        });
}

torchfea_status torchfea_create_fea_controller(torchfea_handle_fea_controller **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_fea_controller{std::make_shared<torchfea::FEAController>()};
        });
}

torchfea_status torchfea_destroy_fea_controller(torchfea_handle_fea_controller *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::FEAController>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_assembly(const char *p_device, torchfea_handle_assembly **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_assembly{std::make_shared<torchfea::Assembly>(device(p_device))};
        });
}

torchfea_status torchfea_destroy_assembly(torchfea_handle_assembly *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Assembly>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_FEAController_set_assembly(
    const torchfea_handle_fea_controller *p_controller, const torchfea_handle_assembly *p_assembly)
{
    return guard(
        [&]
        {
            object<torchfea::FEAController>(p_controller)->m_assembly =
                object<torchfea::Assembly>(p_assembly);
        });
}

torchfea_status torchfea_function_FEAController_set_solver(const torchfea_handle_fea_controller *p_controller,
                                                           const torchfea_handle_base_solver *p_solver)
{
    return guard(
        [&]
        {
            object<torchfea::FEAController>(p_controller)->m_solver =
                object<torchfea::StaticImplicitSolver>(p_solver);
        });
}

torchfea_status torchfea_function_FEAController_get_assembly(
    const torchfea_handle_fea_controller *p_controller, torchfea_handle_assembly **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            const auto model = object<torchfea::FEAController>(p_controller);
            if (!model->m_assembly)
            {
                throw std::invalid_argument("The controller assembly is unset.");
            }
            *required(p_out_object) = new torchfea_handle_assembly{model->m_assembly};
        });
}

torchfea_status torchfea_function_FEAController_get_solver(const torchfea_handle_fea_controller *p_controller,
                                                           torchfea_handle_base_solver **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            const auto model = object<torchfea::FEAController>(p_controller);
            if (!model->m_solver)
            {
                throw std::invalid_argument("The controller solver is unset.");
            }
            *required(p_out_object) = new torchfea_handle_base_solver{model->m_solver};
        });
}

torchfea_status torchfea_function_FEAController_initialize(const torchfea_handle_fea_controller *p_controller)
{
    return guard(
        [&]
        {
            object<torchfea::FEAController>(p_controller)->initialize();
        });
}

torchfea_status torchfea_function_FEAController_change_device(
    const torchfea_handle_fea_controller *p_controller, const char *p_device)
{
    return guard(
        [&]
        {
            object<torchfea::FEAController>(p_controller)->change_device(device(p_device));
        });
}

torchfea_status torchfea_function_FEAController_solve(const torchfea_handle_fea_controller *p_controller,
                                                      const torchfea_handle_tensor *p_gc0,
                                                      const int p_initialize,
                                                      const int p_need_jacobian,
                                                      torchfea_handle_static_result **p_out_result)
{
    reset(p_out_result);
    return guard(
        [&]
        {
            required(p_out_result);
            const auto result = std::dynamic_pointer_cast<torchfea::StaticResult>(
                object<torchfea::FEAController>(p_controller)
                    ->solve(optional_tensor(p_gc0), p_initialize != 0, p_need_jacobian != 0));
            if (!result)
            {
                throw std::runtime_error("The solver returned a non-static result.");
            }
            *required(p_out_result) = new torchfea_handle_static_result{result};
        });
}

torchfea_status torchfea_function_FEAController_save_model(const torchfea_handle_fea_controller *p_controller,
                                                           const char *p_path)
{
    return guard(
        [&]
        {
            object<torchfea::FEAController>(p_controller)
                ->save_model(std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))));
        });
}

torchfea_status torchfea_function_FEAController_load_model(const char *p_path,
                                                           torchfea_handle_fea_controller **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_fea_controller{torchfea::load_model(
                std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))))};
        });
}

torchfea_status torchfea_function_FEAController_get_model_hash(
    const torchfea_handle_fea_controller *p_controller,
    char *p_buffer,
    const size_t p_capacity,
    size_t *p_required)
{
    return guard(
        [&]
        {
            copy_string(object<torchfea::FEAController>(p_controller)->get_model_hash(),
                        p_buffer,
                        p_capacity,
                        p_required);
        });
}

torchfea_status torchfea_function_FEAController_export_inp(const torchfea_handle_fea_controller *p_controller,
                                                           const char *p_path,
                                                           const int p_native_interactions)
{
    return guard(
        [&]
        {
            object<torchfea::FEAController>(p_controller)
                ->export_inp(std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))),
                             true,
                             .1,
                             1e-6,
                             .1,
                             1000,
                             p_native_interactions != 0);
        });
}

torchfea_status torchfea_function_Assembly_add_part(const torchfea_handle_assembly *p_assembly,
                                                    const torchfea_handle_part *p_part,
                                                    const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)
                ->add_part(object<torchfea::Part>(p_part), std::string(required(p_name)));
        });
}

torchfea_status torchfea_function_Assembly_get_part(const torchfea_handle_assembly *p_assembly,
                                                    const char *p_name,
                                                    torchfea_handle_part **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_part{object<torchfea::Assembly>(p_assembly)->get_part(required(p_name))};
        });
}

torchfea_status torchfea_function_Assembly_delete_part(const torchfea_handle_assembly *p_assembly,
                                                       const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->delete_part(required(p_name));
        });
}

torchfea_status torchfea_function_Assembly_add_instance(const torchfea_handle_assembly *p_assembly,
                                                        const torchfea_handle_instance *p_instance,
                                                        const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)
                ->add_instance(object<torchfea::Instance>(p_instance), std::string(required(p_name)));
        });
}

torchfea_status torchfea_function_Assembly_get_instance(const torchfea_handle_assembly *p_assembly,
                                                        const char *p_name,
                                                        torchfea_handle_instance **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_instance{
                object<torchfea::Assembly>(p_assembly)->get_instance(required(p_name))};
        });
}

torchfea_status torchfea_function_Assembly_delete_instance(const torchfea_handle_assembly *p_assembly,
                                                           const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->delete_instance(required(p_name));
        });
}

torchfea_status torchfea_function_Assembly_add_reference_point(
    const torchfea_handle_assembly *p_assembly,
    const torchfea_handle_reference_point *p_reference_point,
    const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)
                ->add_reference_point(object<torchfea::ReferencePoint>(p_reference_point),
                                      std::string(required(p_name)));
        });
}

torchfea_status torchfea_function_Assembly_get_reference_point(const torchfea_handle_assembly *p_assembly,
                                                               const char *p_name,
                                                               torchfea_handle_reference_point **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_reference_point{
                object<torchfea::Assembly>(p_assembly)->get_reference_point(required(p_name))};
        });
}

torchfea_status torchfea_function_Assembly_delete_reference_point(const torchfea_handle_assembly *p_assembly,
                                                                  const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->delete_reference_point(required(p_name));
        });
}

torchfea_status torchfea_function_Assembly_add_load(const torchfea_handle_assembly *p_assembly,
                                                    const torchfea_handle_base_load *p_load,
                                                    const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)
                ->add_load(object<torchfea::BaseLoad>(p_load), std::string(required(p_name)));
        });
}

torchfea_status torchfea_function_Assembly_get_load(const torchfea_handle_assembly *p_assembly,
                                                    const char *p_name,
                                                    torchfea_handle_base_load **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_base_load{
                object<torchfea::Assembly>(p_assembly)->get_load(required(p_name))};
        });
}

torchfea_status torchfea_function_Assembly_delete_load(const torchfea_handle_assembly *p_assembly,
                                                       const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->delete_load(required(p_name));
        });
}

torchfea_status torchfea_function_Assembly_add_constraint(const torchfea_handle_assembly *p_assembly,
                                                          const torchfea_handle_base_constraint *p_constraint,
                                                          const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)
                ->add_constraint(object<torchfea::BaseConstraint>(p_constraint),
                                 std::string(required(p_name)));
        });
}

torchfea_status torchfea_function_Assembly_get_constraint(const torchfea_handle_assembly *p_assembly,
                                                          const char *p_name,
                                                          torchfea_handle_base_constraint **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_base_constraint{
                object<torchfea::Assembly>(p_assembly)->get_constraint(required(p_name))};
        });
}

torchfea_status torchfea_function_Assembly_delete_constraint(const torchfea_handle_assembly *p_assembly,
                                                             const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->delete_constraint(required(p_name));
        });
}

torchfea_status torchfea_function_Assembly_add_boundary(const torchfea_handle_assembly *p_assembly,
                                                        const torchfea_handle_base_boundary *p_boundary,
                                                        const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)
                ->add_boundary(object<torchfea::BaseBoundary>(p_boundary), std::string(required(p_name)));
        });
}

torchfea_status torchfea_function_Assembly_get_boundary(const torchfea_handle_assembly *p_assembly,
                                                        const char *p_name,
                                                        torchfea_handle_base_boundary **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_base_boundary{
                object<torchfea::Assembly>(p_assembly)->get_boundary(required(p_name))};
        });
}

torchfea_status torchfea_function_Assembly_delete_boundary(const torchfea_handle_assembly *p_assembly,
                                                           const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->delete_boundary(required(p_name));
        });
}

torchfea_status torchfea_function_Assembly_initialize(const torchfea_handle_assembly *p_assembly)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->initialize();
        });
}

torchfea_status torchfea_function_Assembly_define_required_dofs(const torchfea_handle_assembly *p_assembly)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)->define_required_DoFs();
        });
}

torchfea_status torchfea_function_BaseSolver_get_gc(const torchfea_handle_base_solver *p_solver,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            const auto solver = object<torchfea::BaseSolver>(p_solver);
            if (!solver->m_GC.defined())
            {
                throw std::invalid_argument("The solver has no coordinate state; initialize it first.");
            }
            *p_out_tensor = new torchfea_handle_tensor{solver->m_GC};
        });
}

torchfea_status torchfea_function_BaseSolver_get_rgc_count(const torchfea_handle_base_solver *p_solver,
                                                           size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            *required(p_out_count) = object<torchfea::BaseSolver>(p_solver)->m_RGC.size();
        });
}

torchfea_status torchfea_function_BaseSolver_get_rgc(const torchfea_handle_base_solver *p_solver,
                                                     const size_t p_index,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor =
                new torchfea_handle_tensor{object<torchfea::BaseSolver>(p_solver)->m_RGC.at(p_index)};
        });
}

torchfea_status torchfea_function_Assembly_assemble_force(const torchfea_handle_assembly *p_assembly,
                                                          const torchfea_handle_tensor *p_gc,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{
                object<torchfea::Assembly>(p_assembly)->assemble_force({}, tensor(p_gc))};
        });
}

torchfea_status torchfea_function_Assembly_total_potential_energy(const torchfea_handle_assembly *p_assembly,
                                                                  const torchfea_handle_tensor *p_gc,
                                                                  torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{
                object<torchfea::Assembly>(p_assembly)->_total_Potential_Energy({}, tensor(p_gc))};
        });
}

torchfea_status torchfea_function_Assembly_assemble_stiffness_matrix(
    const torchfea_handle_assembly *p_assembly,
    const torchfea_handle_tensor *p_gc,
    torchfea_handle_tensor **p_out_residual,
    torchfea_handle_tensor **p_out_indices,
    torchfea_handle_tensor **p_out_values)
{
    reset(p_out_residual);
    reset(p_out_indices);
    reset(p_out_values);
    return guard(
        [&]
        {
            required(p_out_residual);
            required(p_out_indices);
            required(p_out_values);
            tensors3(object<torchfea::Assembly>(p_assembly)->assemble_Stiffness_Matrix({}, tensor(p_gc)),
                     p_out_residual,
                     p_out_indices,
                     p_out_values);
        });
}

torchfea_status torchfea_function_Assembly_get_object_count(const torchfea_handle_assembly *p_assembly,
                                                            const torchfea_registry p_registry,
                                                            size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            required(p_out_count);
            const auto assembly = object<torchfea::Assembly>(p_assembly);
            std::vector<std::string> keys;
            switch (p_registry)
            {
                case TORCHFEA_PARTS:
                    for (const auto &[name, entry] : assembly->m_parts)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_INSTANCES:
                    for (const auto &[name, entry] : assembly->m_instances)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_REFERENCE_POINTS:
                    for (const auto &[name, entry] : assembly->m_reference_points)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_LOADS:
                    for (const auto &[name, entry] : assembly->m_loads)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_CONSTRAINTS:
                    for (const auto &[name, entry] : assembly->m_constraints)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_BOUNDARIES:
                    for (const auto &[name, entry] : assembly->m_boundarys)
                    {
                        keys.push_back(name);
                    }
                    break;
                default:
                    throw std::invalid_argument("Unknown assembly registry.");
            }
            *required(p_out_count) = keys.size();
        });
}

torchfea_status torchfea_function_Assembly_get_object_name(const torchfea_handle_assembly *p_assembly,
                                                           const torchfea_registry p_registry,
                                                           const size_t p_index,
                                                           char *p_buffer,
                                                           const size_t p_capacity,
                                                           size_t *p_required)
{
    return guard(
        [&]
        {
            const auto assembly = object<torchfea::Assembly>(p_assembly);
            std::vector<std::string> keys;
            switch (p_registry)
            {
                case TORCHFEA_PARTS:
                    for (const auto &[name, entry] : assembly->m_parts)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_INSTANCES:
                    for (const auto &[name, entry] : assembly->m_instances)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_REFERENCE_POINTS:
                    for (const auto &[name, entry] : assembly->m_reference_points)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_LOADS:
                    for (const auto &[name, entry] : assembly->m_loads)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_CONSTRAINTS:
                    for (const auto &[name, entry] : assembly->m_constraints)
                    {
                        keys.push_back(name);
                    }
                    break;
                case TORCHFEA_BOUNDARIES:
                    for (const auto &[name, entry] : assembly->m_boundarys)
                    {
                        keys.push_back(name);
                    }
                    break;
                default:
                    throw std::invalid_argument("Unknown assembly registry.");
            }
            copy_string(keys.at(p_index), p_buffer, p_capacity, p_required);
        });
}

torchfea_status torchfea_create_work_condition(torchfea_handle_work_condition **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_work_condition{std::make_shared<torchfea::WorkCondition>()};
        });
}

torchfea_status torchfea_destroy_work_condition(torchfea_handle_work_condition *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::WorkCondition>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_Assembly_get_work_conditions(const torchfea_handle_assembly *p_assembly,
                                                               torchfea_handle_work_condition **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_work_condition{std::make_shared<torchfea::WorkCondition>(
                    object<torchfea::Assembly>(p_assembly)->get_work_conditions())};
        });
}

torchfea_status torchfea_function_Assembly_set_work_conditions(
    const torchfea_handle_assembly *p_assembly, const torchfea_handle_work_condition *p_condition)
{
    return guard(
        [&]
        {
            object<torchfea::Assembly>(p_assembly)
                ->set_work_conditions(*object<torchfea::WorkCondition>(p_condition));
        });
}

torchfea_status torchfea_function_WorkCondition_set_load_parameters(
    const torchfea_handle_work_condition *p_condition,
    const char *p_name,
    const torchfea_handle_tensor *p_parameters)
{
    return guard(
        [&]
        {
            object<torchfea::WorkCondition>(p_condition)
                ->m_load_info.insert_or_assign(required(p_name), tensor(p_parameters));
        });
}

torchfea_status torchfea_function_WorkCondition_get_load_parameters(
    const torchfea_handle_work_condition *p_condition,
    const char *p_name,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{
                object<torchfea::WorkCondition>(p_condition)->m_load_info.at(required(p_name))};
        });
}

torchfea_status torchfea_function_WorkCondition_set_enabled(const torchfea_handle_work_condition *p_condition,
                                                            const torchfea_registry p_registry,
                                                            const char *p_name,
                                                            const int p_enabled)
{
    return guard(
        [&]
        {
            if (p_enabled < -1 || p_enabled > 1)
            {
                throw std::invalid_argument("Enabled flag must be -1, 0 or 1.");
            }
            const auto condition = object<torchfea::WorkCondition>(p_condition);
            const auto enabled =
                p_enabled == -1 ? std::optional<bool>{} : std::optional<bool>{p_enabled != 0};
            switch (p_registry)
            {
                case TORCHFEA_INSTANCES:
                    condition->m_ins_enabled.insert_or_assign(required(p_name), enabled);
                    break;
                case TORCHFEA_LOADS:
                    condition->m_load_enabled.insert_or_assign(required(p_name), enabled);
                    break;
                case TORCHFEA_CONSTRAINTS:
                    condition->m_constraint_enabled.insert_or_assign(required(p_name), enabled);
                    break;
                case TORCHFEA_BOUNDARIES:
                    condition->m_boundary_enabled.insert_or_assign(required(p_name), enabled);
                    break;
                default:
                    throw std::invalid_argument("This registry has no enabled flags.");
            }
        });
}

torchfea_status torchfea_function_BaseObj_set_enabled(const torchfea_handle_base_obj *p_object,
                                                      const int p_enabled)
{
    return guard(
        [&]
        {
            if (p_enabled < -1 || p_enabled > 1)
            {
                throw std::invalid_argument("Enabled flag must be -1, 0 or 1.");
            }
            object<torchfea::BaseObj>(p_object)->m_enabled =
                p_enabled == -1 ? std::optional<bool>{} : std::optional<bool>{p_enabled != 0};
        });
}

torchfea_status torchfea_create_part(const torchfea_handle_tensor *p_nodes,
                                     torchfea_handle_part **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_part{std::make_shared<torchfea::Part>(tensor(p_nodes))};
        });
}

torchfea_status torchfea_destroy_part(torchfea_handle_part *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Part>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_instance(const char *p_part_name,
                                         const torchfea_handle_tensor *p_translation,
                                         const torchfea_handle_tensor *p_rotation,
                                         torchfea_handle_instance **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_instance{std::make_shared<torchfea::Instance>(
                required(p_part_name), optional_tensor(p_translation), optional_tensor(p_rotation))};
        });
}

torchfea_status torchfea_destroy_instance(torchfea_handle_instance *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Instance>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_reference_point(const torchfea_handle_tensor *p_node,
                                                torchfea_handle_reference_point **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_reference_point{
                std::make_shared<torchfea::ReferencePoint>(tensor(p_node))};
        });
}

torchfea_status torchfea_destroy_reference_point(torchfea_handle_reference_point *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::ReferencePoint>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_Part_get_nodes(const torchfea_handle_part *p_object,
                                                 torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Part>(p_object)->m_nodes};
        });
}

torchfea_status torchfea_function_Part_set_nodes(const torchfea_handle_part *p_object,
                                                 const torchfea_handle_tensor *p_nodes)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_object)->m_nodes = tensor(p_nodes);
        });
}

torchfea_status torchfea_function_ReferencePoint_get_node(const torchfea_handle_reference_point *p_object,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ReferencePoint>(p_object)->m_node};
        });
}

torchfea_status torchfea_function_ReferencePoint_set_node(const torchfea_handle_reference_point *p_object,
                                                          const torchfea_handle_tensor *p_node)
{
    return guard(
        [&]
        {
            object<torchfea::ReferencePoint>(p_object)->m_node = tensor(p_node);
        });
}

torchfea_status torchfea_function_BaseLoad_get_parameters(const torchfea_handle_base_load *p_object,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::BaseLoad>(p_object)->m_parameters};
        });
}

torchfea_status torchfea_function_BaseLoad_set_parameters(const torchfea_handle_base_load *p_object,
                                                          const torchfea_handle_tensor *p_parameters)
{
    return guard(
        [&]
        {
            object<torchfea::BaseLoad>(p_object)->m_parameters = tensor(p_parameters);
        });
}

torchfea_status torchfea_function_Instance_get_nodes(const torchfea_handle_instance *p_object,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::Instance>(p_object)->get_nodes()};
        });
}

torchfea_status torchfea_function_Part_add_element(const torchfea_handle_part *p_part,
                                                   const torchfea_handle_base_element *p_element,
                                                   const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->add_element(object<torchfea::BaseElement>(p_element),
                                                        std::string(required(p_name)));
        });
}

torchfea_status torchfea_function_Part_get_element(const torchfea_handle_part *p_part,
                                                   const char *p_name,
                                                   torchfea_handle_base_element **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_base_element{
                object<torchfea::Part>(p_part)->m_elems.at(required(p_name))};
        });
}

torchfea_status torchfea_function_Part_add_node_set(const torchfea_handle_part *p_part,
                                                    const char *p_name,
                                                    const torchfea_handle_tensor *p_indices)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->add_node_set(required(p_name), tensor(p_indices));
        });
}

torchfea_status torchfea_function_Part_get_node_set(const torchfea_handle_part *p_part,
                                                    const char *p_name,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::Part>(p_part)->m_set_nodes.at(required(p_name))};
        });
}

torchfea_status torchfea_function_Part_add_element_set(const torchfea_handle_part *p_part,
                                                       const char *p_name,
                                                       const torchfea_handle_tensor *p_indices)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->add_element_set(required(p_name), tensor(p_indices));
        });
}

torchfea_status torchfea_function_Part_get_element_set(const torchfea_handle_part *p_part,
                                                       const char *p_name,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{
                object<torchfea::Part>(p_part)->m_set_elements.at(required(p_name))};
        });
}

torchfea_status torchfea_function_Part_delete_node_set(const torchfea_handle_part *p_part, const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->delete_node_set(required(p_name));
        });
}

torchfea_status torchfea_function_Part_delete_element_set(const torchfea_handle_part *p_part,
                                                          const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->delete_element_set(required(p_name));
        });
}

torchfea_status torchfea_function_Part_delete_element(const torchfea_handle_part *p_part, const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->delete_element(required(p_name));
        });
}

torchfea_status torchfea_function_Part_delete_surface_set(const torchfea_handle_part *p_part,
                                                          const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->delete_surface_set(required(p_name));
        });
}

torchfea_status torchfea_function_Part_add_surface_set(const torchfea_handle_part *p_part,
                                                       const char *p_name,
                                                       const torchfea_handle_tensor *const *p_element_labels,
                                                       const int64_t *p_face_indices,
                                                       const size_t p_group_count)
{
    return guard(
        [&]
        {
            const auto labels = array(p_element_labels, p_group_count);
            const auto faces = array(p_face_indices, p_group_count);
            std::vector<std::pair<torch::Tensor, int64_t>> groups;
            for (size_t group_index = 0; group_index < p_group_count; ++group_index)
            {
                groups.emplace_back(tensor(labels[group_index]), faces[group_index]);
            }
            object<torchfea::Part>(p_part)->add_surface_set(required(p_name), std::move(groups));
        });
}

torchfea_status torchfea_function_Part_initialize(const torchfea_handle_part *p_part)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->initialize();
        });
}

torchfea_status torchfea_function_Part_merge_elements(const torchfea_handle_part *p_part,
                                                      const char *const *p_names,
                                                      const size_t p_count,
                                                      const char *p_new_name)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->merge_elements(names(p_names, p_count), required(p_new_name));
        });
}

torchfea_status torchfea_function_Part_convert_linear_to_quadratic_elements(
    const torchfea_handle_part *p_part,
    const char *const *p_names,
    const char *const *p_new_names,
    const size_t p_count,
    const int p_update_node_sets)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->convert_linear_to_quadratic_elements(
                names(p_names, p_count), names(p_new_names, p_count), p_update_node_sets != 0);
        });
}

torchfea_status torchfea_create_c3d4(const torchfea_handle_tensor *p_labels,
                                     const torchfea_handle_tensor *p_connectivity,
                                     torchfea_handle_c3d4 **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_c3d4{
                std::make_shared<torchfea::C3D4>(tensor(p_labels), tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_c3d4(torchfea_handle_c3d4 *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::C3D4>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_c3d10(const torchfea_handle_tensor *p_labels,
                                      const torchfea_handle_tensor *p_connectivity,
                                      torchfea_handle_c3d10 **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_c3d10{
                std::make_shared<torchfea::C3D10>(tensor(p_labels), tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_c3d10(torchfea_handle_c3d10 *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::C3D10>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_c3d6(const torchfea_handle_tensor *p_labels,
                                     const torchfea_handle_tensor *p_connectivity,
                                     torchfea_handle_c3d6 **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_c3d6{
                std::make_shared<torchfea::C3D6>(tensor(p_labels), tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_c3d6(torchfea_handle_c3d6 *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::C3D6>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_c3d15(const torchfea_handle_tensor *p_labels,
                                      const torchfea_handle_tensor *p_connectivity,
                                      torchfea_handle_c3d15 **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_c3d15{
                std::make_shared<torchfea::C3D15>(tensor(p_labels), tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_c3d15(torchfea_handle_c3d15 *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::C3D15>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_c3d8(const torchfea_handle_tensor *p_labels,
                                     const torchfea_handle_tensor *p_connectivity,
                                     torchfea_handle_c3d8 **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_c3d8{
                std::make_shared<torchfea::C3D8>(tensor(p_labels), tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_c3d8(torchfea_handle_c3d8 *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::C3D8>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_c3d20(const torchfea_handle_tensor *p_labels,
                                      const torchfea_handle_tensor *p_connectivity,
                                      torchfea_handle_c3d20 **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_c3d20{
                std::make_shared<torchfea::C3D20>(tensor(p_labels), tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_c3d20(torchfea_handle_c3d20 *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::C3D20>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_BaseElement_set_materials(const torchfea_handle_base_element *p_element,
                                                            const torchfea_handle_materials_base *p_material,
                                                            const char *p_name,
                                                            const torchfea_handle_tensor *p_element_indices)
{
    return guard(
        [&]
        {
            object<torchfea::BaseElement>(p_element)->set_materials(
                object<torchfea::MaterialsBase>(p_material),
                p_name ? std::optional<std::string>{p_name} : std::nullopt,
                optional_tensor(p_element_indices));
        });
}

torchfea_status torchfea_function_BaseElement_get_material(const torchfea_handle_base_element *p_element,
                                                           const char *p_name,
                                                           torchfea_handle_materials_base **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_materials_base{
                object<torchfea::BaseElement>(p_element)->m_materials.at(required(p_name))};
        });
}

torchfea_status torchfea_function_BaseElement_delete_material(const torchfea_handle_base_element *p_element,
                                                              const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::BaseElement>(p_element)->delete_material(
                p_name ? std::optional<std::string>{p_name} : std::nullopt);
        });
}

torchfea_status torchfea_function_BaseElement_set_density(const torchfea_handle_base_element *p_element,
                                                          const torchfea_handle_tensor *p_density)
{
    return guard(
        [&]
        {
            object<torchfea::BaseElement>(p_element)->set_density(tensor(p_density));
        });
}

torchfea_status torchfea_function_BaseElement_get_density(const torchfea_handle_base_element *p_element,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::BaseElement>(p_element)->get_density()};
        });
}

torchfea_status torchfea_create_linear_elastic(const torchfea_handle_tensor *p_E,
                                               const torchfea_handle_tensor *p_nu,
                                               torchfea_handle_linear_elastic **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_linear_elastic{
                std::make_shared<torchfea::LinearElastic>(tensor(p_E), tensor(p_nu))};
        });
}

torchfea_status torchfea_destroy_linear_elastic(torchfea_handle_linear_elastic *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::LinearElastic>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_LinearElastic_get_e(const torchfea_handle_linear_elastic *p_object,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::LinearElastic>(p_object)->m_E};
        });
}

torchfea_status torchfea_function_LinearElastic_set_e(const torchfea_handle_linear_elastic *p_object,
                                                      const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            const auto material = object<torchfea::LinearElastic>(p_object);
            const auto replacement = torchfea::LinearElastic(tensor(p_value), material->m_nu);
            material->m_E = replacement.m_E;
            material->m_nu = replacement.m_nu;
            material->m_lambda_ = replacement.m_lambda_;
            material->m_mu = replacement.m_mu;
        });
}

torchfea_status torchfea_function_LinearElastic_get_nu(const torchfea_handle_linear_elastic *p_object,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::LinearElastic>(p_object)->m_nu};
        });
}

torchfea_status torchfea_function_LinearElastic_set_nu(const torchfea_handle_linear_elastic *p_object,
                                                       const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            const auto material = object<torchfea::LinearElastic>(p_object);
            const auto replacement = torchfea::LinearElastic(material->m_E, tensor(p_value));
            material->m_E = replacement.m_E;
            material->m_nu = replacement.m_nu;
            material->m_lambda_ = replacement.m_lambda_;
            material->m_mu = replacement.m_mu;
        });
}

torchfea_status torchfea_create_neo_hookean(const torchfea_handle_tensor *p_mu,
                                            const torchfea_handle_tensor *p_kappa,
                                            torchfea_handle_neo_hookean **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_neo_hookean{
                std::make_shared<torchfea::NeoHookean>(tensor(p_mu), tensor(p_kappa))};
        });
}

torchfea_status torchfea_destroy_neo_hookean(torchfea_handle_neo_hookean *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::NeoHookean>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_NeoHookean_get_mu(const torchfea_handle_neo_hookean *p_object,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::NeoHookean>(p_object)->get_mu()};
        });
}

torchfea_status torchfea_function_NeoHookean_set_mu(const torchfea_handle_neo_hookean *p_object,
                                                    const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::NeoHookean>(p_object)->set_mu(tensor(p_value));
        });
}

torchfea_status torchfea_function_NeoHookean_get_kappa(const torchfea_handle_neo_hookean *p_object,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::NeoHookean>(p_object)->get_kappa()};
        });
}

torchfea_status torchfea_function_NeoHookean_set_kappa(const torchfea_handle_neo_hookean *p_object,
                                                       const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::NeoHookean>(p_object)->set_kappa(tensor(p_value));
        });
}

torchfea_status torchfea_create_neo_hookean_lnj(const torchfea_handle_tensor *p_mu,
                                                const torchfea_handle_tensor *p_kappa,
                                                torchfea_handle_neo_hookean_lnj **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_neo_hookean_lnj{
                std::make_shared<torchfea::NeoHookeanLnJ>(tensor(p_mu), tensor(p_kappa))};
        });
}

torchfea_status torchfea_destroy_neo_hookean_lnj(torchfea_handle_neo_hookean_lnj *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::NeoHookeanLnJ>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_mu(const torchfea_handle_neo_hookean_lnj *p_object,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::NeoHookeanLnJ>(p_object)->get_mu()};
        });
}

torchfea_status torchfea_function_NeoHookeanLnJ_set_mu(const torchfea_handle_neo_hookean_lnj *p_object,
                                                       const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::NeoHookeanLnJ>(p_object)->set_mu(tensor(p_value));
        });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_kappa(const torchfea_handle_neo_hookean_lnj *p_object,
                                                          torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::NeoHookeanLnJ>(p_object)->get_kappa()};
        });
}

torchfea_status torchfea_function_NeoHookeanLnJ_set_kappa(const torchfea_handle_neo_hookean_lnj *p_object,
                                                          const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::NeoHookeanLnJ>(p_object)->set_kappa(tensor(p_value));
        });
}

torchfea_status torchfea_create_mooney_rivlin(const torchfea_handle_tensor *p_c10,
                                              const torchfea_handle_tensor *p_c01,
                                              const torchfea_handle_tensor *p_kappa,
                                              torchfea_handle_mooney_rivlin **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_mooney_rivlin{
                std::make_shared<torchfea::MooneyRivlin>(tensor(p_c10), tensor(p_c01), tensor(p_kappa))};
        });
}

torchfea_status torchfea_destroy_mooney_rivlin(torchfea_handle_mooney_rivlin *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::MooneyRivlin>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_MooneyRivlin_get_c10(const torchfea_handle_mooney_rivlin *p_object,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::MooneyRivlin>(p_object)->m_c10};
        });
}

torchfea_status torchfea_function_MooneyRivlin_set_c10(const torchfea_handle_mooney_rivlin *p_object,
                                                       const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::MooneyRivlin>(p_object)->m_c10 = tensor(p_value);
        });
}

torchfea_status torchfea_function_MooneyRivlin_get_c01(const torchfea_handle_mooney_rivlin *p_object,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::MooneyRivlin>(p_object)->m_c01};
        });
}

torchfea_status torchfea_function_MooneyRivlin_set_c01(const torchfea_handle_mooney_rivlin *p_object,
                                                       const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::MooneyRivlin>(p_object)->m_c01 = tensor(p_value);
        });
}

torchfea_status torchfea_function_MooneyRivlin_get_kappa(const torchfea_handle_mooney_rivlin *p_object,
                                                         torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::MooneyRivlin>(p_object)->m_kappa};
        });
}

torchfea_status torchfea_function_MooneyRivlin_set_kappa(const torchfea_handle_mooney_rivlin *p_object,
                                                         const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::MooneyRivlin>(p_object)->m_kappa = tensor(p_value);
        });
}

torchfea_status torchfea_create_yeoh(const torchfea_handle_tensor *p_c1,
                                     const torchfea_handle_tensor *p_c2,
                                     const torchfea_handle_tensor *p_c3,
                                     const torchfea_handle_tensor *p_kappa,
                                     torchfea_handle_yeoh **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_yeoh{
                std::make_shared<torchfea::Yeoh>(tensor(p_c1), tensor(p_c2), tensor(p_c3), tensor(p_kappa))};
        });
}

torchfea_status torchfea_destroy_yeoh(torchfea_handle_yeoh *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Yeoh>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_Yeoh_get_c1(const torchfea_handle_yeoh *p_object,
                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Yeoh>(p_object)->m_c1};
        });
}

torchfea_status torchfea_function_Yeoh_set_c1(const torchfea_handle_yeoh *p_object,
                                              const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Yeoh>(p_object)->m_c1 = tensor(p_value);
        });
}

torchfea_status torchfea_function_Yeoh_get_c2(const torchfea_handle_yeoh *p_object,
                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Yeoh>(p_object)->m_c2};
        });
}

torchfea_status torchfea_function_Yeoh_set_c2(const torchfea_handle_yeoh *p_object,
                                              const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Yeoh>(p_object)->m_c2 = tensor(p_value);
        });
}

torchfea_status torchfea_function_Yeoh_get_c3(const torchfea_handle_yeoh *p_object,
                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Yeoh>(p_object)->m_c3};
        });
}

torchfea_status torchfea_function_Yeoh_set_c3(const torchfea_handle_yeoh *p_object,
                                              const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Yeoh>(p_object)->m_c3 = tensor(p_value);
        });
}

torchfea_status torchfea_function_Yeoh_get_kappa(const torchfea_handle_yeoh *p_object,
                                                 torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Yeoh>(p_object)->m_kappa};
        });
}

torchfea_status torchfea_function_Yeoh_set_kappa(const torchfea_handle_yeoh *p_object,
                                                 const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Yeoh>(p_object)->m_kappa = tensor(p_value);
        });
}

torchfea_status torchfea_create_gent(const torchfea_handle_tensor *p_mu,
                                     const torchfea_handle_tensor *p_Jm,
                                     const torchfea_handle_tensor *p_kappa,
                                     torchfea_handle_gent **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_gent{
                std::make_shared<torchfea::Gent>(tensor(p_mu), tensor(p_Jm), tensor(p_kappa))};
        });
}

torchfea_status torchfea_destroy_gent(torchfea_handle_gent *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Gent>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_Gent_get_mu(const torchfea_handle_gent *p_object,
                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Gent>(p_object)->m_mu};
        });
}

torchfea_status torchfea_function_Gent_set_mu(const torchfea_handle_gent *p_object,
                                              const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Gent>(p_object)->m_mu = tensor(p_value);
        });
}

torchfea_status torchfea_function_Gent_get_jm(const torchfea_handle_gent *p_object,
                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Gent>(p_object)->m_Jm};
        });
}

torchfea_status torchfea_function_Gent_set_jm(const torchfea_handle_gent *p_object,
                                              const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Gent>(p_object)->m_Jm = tensor(p_value);
        });
}

torchfea_status torchfea_function_Gent_get_kappa(const torchfea_handle_gent *p_object,
                                                 torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Gent>(p_object)->m_kappa};
        });
}

torchfea_status torchfea_function_Gent_set_kappa(const torchfea_handle_gent *p_object,
                                                 const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Gent>(p_object)->m_kappa = tensor(p_value);
        });
}

torchfea_status torchfea_create_arruda_boyce(const torchfea_handle_tensor *p_mu,
                                             const torchfea_handle_tensor *p_N,
                                             const torchfea_handle_tensor *p_kappa,
                                             torchfea_handle_arruda_boyce **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_arruda_boyce{
                std::make_shared<torchfea::ArrudaBoyce>(tensor(p_mu), tensor(p_N), tensor(p_kappa))};
        });
}

torchfea_status torchfea_destroy_arruda_boyce(torchfea_handle_arruda_boyce *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::ArrudaBoyce>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_ArrudaBoyce_get_mu(const torchfea_handle_arruda_boyce *p_object,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ArrudaBoyce>(p_object)->m_mu};
        });
}

torchfea_status torchfea_function_ArrudaBoyce_set_mu(const torchfea_handle_arruda_boyce *p_object,
                                                     const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ArrudaBoyce>(p_object)->m_mu = tensor(p_value);
        });
}

torchfea_status torchfea_function_ArrudaBoyce_get_n(const torchfea_handle_arruda_boyce *p_object,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ArrudaBoyce>(p_object)->m_N};
        });
}

torchfea_status torchfea_function_ArrudaBoyce_set_n(const torchfea_handle_arruda_boyce *p_object,
                                                    const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ArrudaBoyce>(p_object)->m_N = tensor(p_value);
        });
}

torchfea_status torchfea_function_ArrudaBoyce_get_kappa(const torchfea_handle_arruda_boyce *p_object,
                                                        torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ArrudaBoyce>(p_object)->m_kappa};
        });
}

torchfea_status torchfea_function_ArrudaBoyce_set_kappa(const torchfea_handle_arruda_boyce *p_object,
                                                        const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ArrudaBoyce>(p_object)->m_kappa = tensor(p_value);
        });
}

torchfea_status torchfea_create_ogden(const torchfea_handle_tensor *p_mu,
                                      const torchfea_handle_tensor *p_alpha,
                                      const torchfea_handle_tensor *p_kappa,
                                      torchfea_handle_ogden **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_ogden{
                std::make_shared<torchfea::Ogden>(tensor(p_mu), tensor(p_alpha), tensor(p_kappa))};
        });
}

torchfea_status torchfea_destroy_ogden(torchfea_handle_ogden *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Ogden>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_Ogden_get_mu(const torchfea_handle_ogden *p_object,
                                               torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Ogden>(p_object)->m_mu};
        });
}

torchfea_status torchfea_function_Ogden_set_mu(const torchfea_handle_ogden *p_object,
                                               const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Ogden>(p_object)->m_mu = tensor(p_value);
        });
}

torchfea_status torchfea_function_Ogden_get_alpha(const torchfea_handle_ogden *p_object,
                                                  torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Ogden>(p_object)->m_alpha};
        });
}

torchfea_status torchfea_function_Ogden_set_alpha(const torchfea_handle_ogden *p_object,
                                                  const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Ogden>(p_object)->m_alpha = tensor(p_value);
        });
}

torchfea_status torchfea_function_Ogden_get_kappa(const torchfea_handle_ogden *p_object,
                                                  torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{object<torchfea::Ogden>(p_object)->m_kappa};
        });
}

torchfea_status torchfea_function_Ogden_set_kappa(const torchfea_handle_ogden *p_object,
                                                  const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::Ogden>(p_object)->m_kappa = tensor(p_value);
        });
}

torchfea_status torchfea_function_MaterialsBase_strain_energy_density_c3(
    const torchfea_handle_materials_base *p_material,
    const torchfea_handle_tensor *p_f,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{
                object<torchfea::MaterialsBase>(p_material)->strain_energy_density_C3(tensor(p_f))};
        });
}

torchfea_status torchfea_function_MaterialsBase_material_constitutive_c3(
    const torchfea_handle_materials_base *p_material,
    const torchfea_handle_tensor *p_f,
    torchfea_handle_tensor **p_out_stress,
    torchfea_handle_tensor **p_out_tangent)
{
    reset(p_out_stress);
    reset(p_out_tangent);
    return guard(
        [&]
        {
            required(p_out_stress);
            required(p_out_tangent);
            required(p_out_stress);
            required(p_out_tangent);
            const auto response =
                object<torchfea::MaterialsBase>(p_material)->material_Constitutive_C3(tensor(p_f));
            auto stress = std::make_unique<torchfea_handle_tensor>(response.first);
            auto tangent = std::make_unique<torchfea_handle_tensor>(response.second);
            *p_out_stress = stress.release();
            *p_out_tangent = tangent.release();
        });
}

torchfea_status torchfea_create_boundary_condition(const char *p_instance_name,
                                                   const char *p_node_set,
                                                   const int64_t *p_dofs,
                                                   const size_t p_dof_count,
                                                   torchfea_handle_boundary_condition **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_boundary_condition{std::make_shared<torchfea::BoundaryCondition>(
                    required(p_instance_name), required(p_node_set), array(p_dofs, p_dof_count))};
        });
}

torchfea_status torchfea_destroy_boundary_condition(torchfea_handle_boundary_condition *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::BoundaryCondition>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_boundary_condition_rp(const char *p_rp_name,
                                                      const int64_t *p_dofs,
                                                      const size_t p_dof_count,
                                                      torchfea_handle_boundary_condition_rp **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_boundary_condition_rp{std::make_shared<torchfea::BoundaryConditionRp>(
                    required(p_rp_name), array(p_dofs, p_dof_count))};
        });
}

torchfea_status torchfea_destroy_boundary_condition_rp(torchfea_handle_boundary_condition_rp *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::BoundaryConditionRp>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_couple(const char *p_instance_name,
                                       const char *p_node_set,
                                       const char *p_rp_name,
                                       torchfea_handle_couple **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_couple{std::make_shared<torchfea::Couple>(
                required(p_instance_name), required(p_node_set), required(p_rp_name))};
        });
}

torchfea_status torchfea_destroy_couple(torchfea_handle_couple *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Couple>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_pressure(const char *p_instance_name,
                                         const char *p_surface_set,
                                         const double p_pressure,
                                         torchfea_handle_pressure **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_pressure{std::make_shared<torchfea::Pressure>(
                required(p_instance_name), required(p_surface_set), p_pressure)};
        });
}

torchfea_status torchfea_destroy_pressure(torchfea_handle_pressure *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Pressure>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_concentrate_force(const char *p_rp_name,
                                                  const double *p_force,
                                                  torchfea_handle_concentrate_force **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_concentrate_force{std::make_shared<torchfea::ConcentrateForce>(
                    required(p_rp_name), array(required(p_force), 3))};
        });
}

torchfea_status torchfea_destroy_concentrate_force(torchfea_handle_concentrate_force *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::ConcentrateForce>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_moment(const char *p_rp_name,
                                       const double *p_moment,
                                       torchfea_handle_moment **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_moment{
                std::make_shared<torchfea::Moment>(required(p_rp_name), array(required(p_moment), 3))};
        });
}

torchfea_status torchfea_destroy_moment(torchfea_handle_moment *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Moment>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_body_force(const char *p_instance_name,
                                           const char *p_element_name,
                                           const double *p_force_density,
                                           torchfea_handle_body_force **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_body_force{std::make_shared<torchfea::BodyForce>(
                required(p_instance_name), required(p_element_name), array(required(p_force_density), 3))};
        });
}

torchfea_status torchfea_destroy_body_force(torchfea_handle_body_force *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::BodyForce>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_penalty_dof(const char *p_object_name,
                                            const int64_t p_dof,
                                            const double p_target,
                                            const double p_stiffness,
                                            const char *p_object_type,
                                            torchfea_handle_penalty_dof **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_penalty_dof{
                std::make_shared<torchfea::PenaltyDof>(required(p_object_name),
                                                        p_dof,
                                                        p_target,
                                                        p_stiffness,
                                                        p_object_type ? p_object_type : "auto")};
        });
}

torchfea_status torchfea_destroy_penalty_dof(torchfea_handle_penalty_dof *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::PenaltyDof>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_spring_rp_rp(const char *p_rp_name1,
                                             const char *p_rp_name2,
                                             const double p_stiffness,
                                             const double *p_rest_length,
                                             torchfea_handle_spring_rp_rp **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_spring_rp_rp{std::make_shared<torchfea::SpringRpRp>(
                    required(p_rp_name1),
                    required(p_rp_name2),
                    p_stiffness,
                    p_rest_length ? std::optional<double>{*p_rest_length} : std::nullopt)};
        });
}

torchfea_status torchfea_destroy_spring_rp_rp(torchfea_handle_spring_rp_rp *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::SpringRpRp>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_spring_rp_point(const char *p_rp_name,
                                                const double *p_point,
                                                const double p_stiffness,
                                                const double *p_rest_length,
                                                torchfea_handle_spring_rp_point **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_spring_rp_point{std::make_shared<torchfea::SpringRpPoint>(
                    required(p_rp_name),
                    array(required(p_point), 3),
                    p_stiffness,
                    p_rest_length ? std::optional<double>{*p_rest_length} : std::nullopt)};
        });
}

torchfea_status torchfea_destroy_spring_rp_point(torchfea_handle_spring_rp_point *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::SpringRpPoint>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_spherical_joint(const char *p_rp_name1,
                                                const char *p_rp_name2,
                                                const torchfea_handle_tensor *p_connection_point,
                                                const double p_stiffness,
                                                torchfea_handle_spherical_joint **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) =
                new torchfea_handle_spherical_joint{std::make_shared<torchfea::SphericalJoint>(
                    required(p_rp_name1), required(p_rp_name2), tensor(p_connection_point), p_stiffness)};
        });
}

torchfea_status torchfea_destroy_spherical_joint(torchfea_handle_spherical_joint *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::SphericalJoint>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_create_single_dof_joint(const char *p_rp_name1,
                                                 const char *p_rp_name2,
                                                 const torchfea_handle_tensor *p_connection_point,
                                                 const torchfea_handle_tensor *p_free_direction,
                                                 const double p_stiffness,
                                                 torchfea_handle_single_dof_joint **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_single_dof_joint{
                std::make_shared<torchfea::SingleDoFJoint>(required(p_rp_name1),
                                                           required(p_rp_name2),
                                                           tensor(p_connection_point),
                                                           tensor(p_free_direction),
                                                           p_stiffness)};
        });
}

torchfea_status torchfea_destroy_single_dof_joint(torchfea_handle_single_dof_joint *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::SingleDoFJoint>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_options_contact_default(torchfea_options_contact *p_out_options)
{
    reset(p_out_options);
    return guard(
        [&]
        {
            required(p_out_options);
            *required(p_out_options) = {1e-5, 40., -.4, -.85, 1.5, .9, 1., 256, .5, 1.5, 1.5};
        });
}

torchfea_status torchfea_create_contact(const char *p_instance_name1,
                                        const char *p_surface_name1,
                                        const char *p_instance_name2,
                                        const char *p_surface_name2,
                                        const torchfea_options_contact *p_options,
                                        torchfea_handle_contact **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            const torchfea_options_contact options =
                p_options ? *p_options
                          : torchfea_options_contact{1e-5, 40., -.4, -.85, 1.5, .9, 1., 256, .5, 1.5, 1.5};
            *required(p_out_object) =
                new torchfea_handle_contact{std::make_shared<torchfea::Contact>(required(p_instance_name1),
                                                                                required(p_instance_name2),
                                                                                required(p_surface_name1),
                                                                                required(p_surface_name2),
                                                                                options.m_penalty_distance_f,
                                                                                options.m_penalty_factor_f,
                                                                                options.m_penalty_start_g,
                                                                                options.m_penalty_end_g,
                                                                                options.m_penalty_threshold_h,
                                                                                options.m_penalty_ratio_h,
                                                                                options.m_mesh_size,
                                                                                options.m_pair_batch_size)};
        });
}

torchfea_status torchfea_destroy_contact(torchfea_handle_contact *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::Contact>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_options_contact_self_default(torchfea_options_contact *p_out_options)
{
    reset(p_out_options);
    return guard(
        [&]
        {
            required(p_out_options);
            *required(p_out_options) = {1e-5, 40., -.8, -.85, 1.5, .9, 1., 256, .5, 1.5, 1.5};
        });
}

torchfea_status torchfea_create_contact_self(const char *p_instance_name1,
                                             const char *p_surface_name1,
                                             const torchfea_options_contact *p_options,
                                             torchfea_handle_contact_self **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            const torchfea_options_contact options =
                p_options ? *p_options
                          : torchfea_options_contact{1e-5, 40., -.8, -.85, 1.5, .9, 1., 256, .5, 1.5, 1.5};
            *required(p_out_object) = new torchfea_handle_contact_self{
                std::make_shared<torchfea::ContactSelf>(required(p_instance_name1),
                                                        required(p_surface_name1),
                                                        options.m_ignore_min_normal,
                                                        options.m_ignore_max_normal,
                                                        options.m_initial_detact_ratio,
                                                        options.m_penalty_distance_f,
                                                        options.m_penalty_factor_f,
                                                        options.m_penalty_start_g,
                                                        options.m_penalty_end_g,
                                                        options.m_penalty_threshold_h,
                                                        options.m_penalty_ratio_h,
                                                        options.m_mesh_size,
                                                        options.m_pair_batch_size)};
        });
}

torchfea_status torchfea_destroy_contact_self(torchfea_handle_contact_self *p_object)
{
    return guard(
        [&]
        {
            if (p_object)
            {
                object<torchfea::ContactSelf>(p_object);
            }
            destroy(p_object);
        });
}

torchfea_status torchfea_function_ContactBase_get_penalty_distance_f(
    const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ContactBase>(p_object)->get_penalty_distance_f()};
        });
}

torchfea_status torchfea_function_ContactBase_set_penalty_distance_f(
    const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ContactBase>(p_object)->set_penalty_distance_f(tensor(p_value));
        });
}

torchfea_status torchfea_function_ContactBase_get_penalty_factor_f(
    const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ContactBase>(p_object)->get_penalty_factor_f()};
        });
}

torchfea_status torchfea_function_ContactBase_set_penalty_factor_f(
    const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ContactBase>(p_object)->set_penalty_factor_f(tensor(p_value));
        });
}

torchfea_status torchfea_function_ContactBase_get_penalty_start_g(
    const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ContactBase>(p_object)->get_penalty_start_g()};
        });
}

torchfea_status torchfea_function_ContactBase_set_penalty_start_g(
    const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ContactBase>(p_object)->set_penalty_start_g(tensor(p_value));
        });
}

torchfea_status torchfea_function_ContactBase_get_penalty_end_g(const torchfea_handle_contact_base *p_object,
                                                                torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ContactBase>(p_object)->get_penalty_end_g()};
        });
}

torchfea_status torchfea_function_ContactBase_set_penalty_end_g(const torchfea_handle_contact_base *p_object,
                                                                const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ContactBase>(p_object)->set_penalty_end_g(tensor(p_value));
        });
}

torchfea_status torchfea_function_ContactBase_get_penalty_threshold_h(
    const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ContactBase>(p_object)->get_penalty_threshold_h()};
        });
}

torchfea_status torchfea_function_ContactBase_set_penalty_threshold_h(
    const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ContactBase>(p_object)->set_penalty_threshold_h(tensor(p_value));
        });
}

torchfea_status torchfea_function_ContactBase_get_penalty_ratio_h(
    const torchfea_handle_contact_base *p_object, torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{object<torchfea::ContactBase>(p_object)->get_penalty_ratio_h()};
        });
}

torchfea_status torchfea_function_ContactBase_set_penalty_ratio_h(
    const torchfea_handle_contact_base *p_object, const torchfea_handle_tensor *p_value)
{
    return guard(
        [&]
        {
            object<torchfea::ContactBase>(p_object)->set_penalty_ratio_h(tensor(p_value));
        });
}

torchfea_status torchfea_function_ContinuousLoad_set_continuation_factor(
    const torchfea_handle_continuous_load *p_object, const double p_factor)
{
    return guard(
        [&]
        {
            object<torchfea::ContinuousLoad>(p_object)->set_continuation_factor(p_factor);
        });
}

torchfea_status torchfea_create_t3(const torchfea_handle_tensor *p_connectivity,
                                   torchfea_handle_t3 **p_out_surface)
{
    reset(p_out_surface);
    return guard(
        [&]
        {
            required(p_out_surface);
            *required(p_out_surface) =
                new torchfea_handle_base_surface{std::make_shared<torchfea::T3>(tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_t3(torchfea_handle_t3 *p_surface)
{
    return guard(
        [&]
        {
            destroy(p_surface);
        });
}

torchfea_status torchfea_create_t6(const torchfea_handle_tensor *p_connectivity,
                                   torchfea_handle_t6 **p_out_surface)
{
    reset(p_out_surface);
    return guard(
        [&]
        {
            required(p_out_surface);
            *required(p_out_surface) =
                new torchfea_handle_base_surface{std::make_shared<torchfea::T6>(tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_t6(torchfea_handle_t6 *p_surface)
{
    return guard(
        [&]
        {
            destroy(p_surface);
        });
}

torchfea_status torchfea_create_q4(const torchfea_handle_tensor *p_connectivity,
                                   torchfea_handle_q4 **p_out_surface)
{
    reset(p_out_surface);
    return guard(
        [&]
        {
            required(p_out_surface);
            *required(p_out_surface) =
                new torchfea_handle_base_surface{std::make_shared<torchfea::Q4>(tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_q4(torchfea_handle_q4 *p_surface)
{
    return guard(
        [&]
        {
            destroy(p_surface);
        });
}

torchfea_status torchfea_create_q8(const torchfea_handle_tensor *p_connectivity,
                                   torchfea_handle_q8 **p_out_surface)
{
    reset(p_out_surface);
    return guard(
        [&]
        {
            required(p_out_surface);
            *required(p_out_surface) =
                new torchfea_handle_base_surface{std::make_shared<torchfea::Q8>(tensor(p_connectivity))};
        });
}

torchfea_status torchfea_destroy_q8(torchfea_handle_q8 *p_surface)
{
    return guard(
        [&]
        {
            destroy(p_surface);
        });
}

torchfea_status torchfea_function_BaseSurface_initialize(const torchfea_handle_base_surface *p_surface,
                                                         const torchfea_handle_part *p_part)
{
    return guard(
        [&]
        {
            value(p_surface)->initialize(*object<torchfea::Part>(p_part));
        });
}

torchfea_status torchfea_function_BaseSurface_gaussian_points_position(
    const torchfea_handle_base_surface *p_surface,
    const torchfea_handle_tensor *p_nodes,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{value(p_surface)->gaussian_points_position(tensor(p_nodes))};
        });
}

torchfea_status torchfea_function_BaseSurface_get_gaussian_normal(
    const torchfea_handle_base_surface *p_surface,
    const torchfea_handle_tensor *p_nodes,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{value(p_surface)->get_gaussian_normal(tensor(p_nodes))};
        });
}

torchfea_status torchfea_function_BaseSurface_trimesh(const torchfea_handle_base_surface *p_surface,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{value(p_surface)->trimesh()};
        });
}

torchfea_status torchfea_function_BaseSurface_surf_elems_circ(const torchfea_handle_base_surface *p_surface,
                                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{value(p_surface)->surf_elems_circ()};
        });
}

torchfea_status torchfea_function_BaseSurface_evaluate_shape_functions(
    const torchfea_handle_base_surface *p_surface,
    const torchfea_handle_tensor *p_coordinates,
    torchfea_handle_tensor **p_out_shape,
    torchfea_handle_tensor **p_out_gradient,
    torchfea_handle_tensor **p_out_hessian)
{
    reset(p_out_shape);
    reset(p_out_gradient);
    reset(p_out_hessian);
    return guard(
        [&]
        {
            required(p_out_shape);
            required(p_out_gradient);
            required(p_out_hessian);
            tensors3(value(p_surface)->evaluate_shape_functions(tensor(p_coordinates)),
                     p_out_shape,
                     p_out_gradient,
                     p_out_hessian);
        });
}

torchfea_status torchfea_create_fea_inp(torchfea_handle_fea_inp **p_out_inp)
{
    reset(p_out_inp);
    return guard(
        [&]
        {
            required(p_out_inp);
            *required(p_out_inp) = new torchfea_handle_fea_inp{std::make_shared<torchfea::inp::FeaInp>()};
        });
}

torchfea_status torchfea_function_FeaInp_read_inp(const torchfea_handle_fea_inp *p_inp, const char *p_path)
{
    return guard(
        [&]
        {
            value(p_inp)->read_inp(
                std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))));
        });
}

torchfea_status torchfea_function_FeaInp_write_inp(const torchfea_handle_fea_inp *p_inp, const char *p_path)
{
    return guard(
        [&]
        {
            value(p_inp)->write_inp(
                std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))));
        });
}

torchfea_status torchfea_function_FeaInp_read_text(const torchfea_handle_fea_inp *p_inp, const char *p_text)
{
    return guard(
        [&]
        {
            value(p_inp)->read_text(required(p_text));
        });
}

torchfea_status torchfea_function_FeaInp_append_line(const torchfea_handle_fea_inp *p_inp,
                                                      const char *p_line)
{
    return guard(
        [&]
        {
            value(p_inp)->append_line(required(p_line));
        });
}

torchfea_status torchfea_function_FeaInp_to_text(const torchfea_handle_fea_inp *p_inp,
                                                  char *p_buffer,
                                                  const size_t p_capacity,
                                                  size_t *p_required)
{
    return guard(
        [&]
        {
            copy_string(value(p_inp)->to_text(), p_buffer, p_capacity, p_required);
        });
}

torchfea_status torchfea_function_FeaInp_to_controller(const torchfea_handle_fea_inp *p_inp,
                                                        const int p_create_instances,
                                                        torchfea_handle_fea_controller **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            *required(p_out_object) = new torchfea_handle_fea_controller{
                torchfea::from_inp(*value(p_inp), p_create_instances != 0)};
        });
}

torchfea_status torchfea_function_FeaInp_from_controller(const torchfea_handle_fea_controller *p_controller,
                                                          const int p_native_interactions,
                                                          torchfea_handle_fea_inp **p_out_inp)
{
    reset(p_out_inp);
    return guard(
        [&]
        {
            required(p_out_inp);
            *required(p_out_inp) = new torchfea_handle_fea_inp{std::make_shared<torchfea::inp::FeaInp>(
                object<torchfea::FEAController>(p_controller)
                    ->to_inp(true, .1, 1e-6, .1, 1000, p_native_interactions != 0))};
        });
}

torchfea_status torchfea_options_static_default(torchfea_options_static *p_out_options)
{
    reset(p_out_options);
    return guard(
        [&]
        {
            required(p_out_options);
            *required(p_out_options) = {10000, 1e-5, 1., 1., 1e-4, .5, 1.5, 12};
        });
}

torchfea_status torchfea_create_static_implicit_solver(const torchfea_options_static *p_options,
                                                       torchfea_handle_static_implicit_solver **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            const torchfea_options_static options =
                p_options ? *p_options : torchfea_options_static{10000, 1e-5, 1., 1., 1e-4, .5, 1.5, 12};
            *required(p_out_object) = new torchfea_handle_static_implicit_solver{
                std::make_shared<torchfea::StaticImplicitSolver>(options.m_maximum_iteration,
                                                                 options.m_tol_error,
                                                                 options.m_initial_increment,
                                                                 options.m_maximum_increment,
                                                                 options.m_minimum_increment,
                                                                 options.m_cutback_factor,
                                                                 options.m_growth_factor,
                                                                 options.m_maximum_cutbacks)};
        });
}

torchfea_status torchfea_destroy_static_implicit_solver(torchfea_handle_static_implicit_solver *p_solver)
{
    return guard(
        [&]
        {
            if (p_solver)
            {
                object<torchfea::StaticImplicitSolver>(p_solver);
            }
            destroy(p_solver);
        });
}

torchfea_status torchfea_function_StaticImplicitSolver_initialize(
    const torchfea_handle_static_implicit_solver *p_solver, const torchfea_handle_assembly *p_assembly)
{
    return guard(
        [&]
        {
            object<torchfea::StaticImplicitSolver>(p_solver)->initialize(
                object<torchfea::Assembly>(p_assembly));
        });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_linear_solver_backend(
    const torchfea_handle_static_implicit_solver *p_solver, char *p_buffer,
    const size_t p_capacity, size_t *p_required)
{
    return guard([&]
    {
        copy_string(object<torchfea::StaticImplicitSolver>(p_solver)->get_linear_solver_backend(),
                    p_buffer, p_capacity, p_required);
    });
}

torchfea_status torchfea_function_StaticImplicitSolver_solve(
    const torchfea_handle_static_implicit_solver *p_solver,
    const torchfea_handle_tensor *p_gc0,
    const int p_need_jacobian,
    torchfea_handle_static_result **p_out_result)
{
    reset(p_out_result);
    return guard(
        [&]
        {
            required(p_out_result);
            const auto state = std::dynamic_pointer_cast<torchfea::StaticResult>(
                object<torchfea::StaticImplicitSolver>(p_solver)->solve(optional_tensor(p_gc0),
                                                                        p_need_jacobian != 0));
            *required(p_out_result) = new torchfea_handle_static_result{state};
        });
}

torchfea_status torchfea_function_StaticResult_load(const char *p_path,
                                                    torchfea_handle_static_result **p_out_result)
{
    reset(p_out_result);
    return guard(
        [&]
        {
            required(p_out_result);
            *required(p_out_result) = new torchfea_handle_static_result{torchfea::StaticResult::load(
                std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))))};
        });
}

torchfea_status torchfea_function_StaticResult_save(const torchfea_handle_static_result *p_result,
                                                    const char *p_path)
{
    return guard(
        [&]
        {
            value(p_result)->save(std::filesystem::path(reinterpret_cast<const char8_t *>(required(p_path))));
        });
}

torchfea_status torchfea_function_StaticResult_get_gc(const torchfea_handle_static_result *p_result,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{value(p_result)->m_GC};
        });
}

torchfea_status torchfea_function_StaticResult_set_gc(const torchfea_handle_static_result *p_result,
                                                      const torchfea_handle_tensor *p_gc)
{
    return guard(
        [&]
        {
            value(p_result)->remove_stored_factorization();
            value(p_result)->m_GC = tensor(p_gc);
        });
}

torchfea_status torchfea_function_StaticResult_get_converged(const torchfea_handle_static_result *p_result,
                                                             int *p_out_converged)
{
    reset(p_out_converged);
    return guard(
        [&]
        {
            required(p_out_converged);
            *required(p_out_converged) = value(p_result)->m_converged ? 1 : 0;
        });
}

torchfea_status torchfea_function_StaticResult_get_work_conditions(
    const torchfea_handle_static_result *p_result, torchfea_handle_work_condition **p_out_object)
{
    reset(p_out_object);
    return guard(
        [&]
        {
            required(p_out_object);
            const auto &condition = value(p_result)->m_work_conditions;
            if (!condition)
            {
                throw std::invalid_argument("The result has no work condition.");
            }
            *required(p_out_object) =
                new torchfea_handle_work_condition{std::make_shared<torchfea::WorkCondition>(*condition)};
        });
}

torchfea_status torchfea_function_StaticResult_get_model_hash(const torchfea_handle_static_result *p_result,
                                                              char *p_buffer,
                                                              const size_t p_capacity,
                                                              size_t *p_required)
{
    return guard(
        [&]
        {
            copy_string(value(p_result)->m_model_hash.value_or(""), p_buffer, p_capacity, p_required);
        });
}

torchfea_status torchfea_function_StaticResult_get_jacobian(const torchfea_handle_static_result *p_result,
                                                            const char *p_load_name,
                                                            torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) =
                new torchfea_handle_tensor{value(p_result)->m_jacobian.at(required(p_load_name))};
        });
}

torchfea_status torchfea_function_StaticResult_remove_stored_factorization(
    const torchfea_handle_static_result *p_result)
{
    return guard(
        [&]
        {
            value(p_result)->remove_stored_factorization();
        });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_jacobian(
    const torchfea_handle_static_implicit_solver *p_solver,
    const torchfea_handle_static_result *p_result,
    const char *const *p_load_names,
    const size_t p_load_count)
{
    return guard(
        [&]
        {
            const auto solver = object<torchfea::StaticImplicitSolver>(p_solver);
            if (!solver->m_assembly)
            {
                throw std::invalid_argument("The solver is not initialized.");
            }
            const auto condition = solver->m_assembly->get_work_conditions();
            const auto restore = c10::make_scope_exit(
                [&]
                {
                    for (const auto &[name, parameters] : condition.m_load_info)
                    {
                        solver->m_assembly->m_loads.at(name)->m_parameters = parameters;
                    }
                });
            value(p_result)->m_jacobian = solver->get_jacobian(
                *value(p_result),
                p_load_count ? std::optional<std::vector<std::string>>{names(p_load_names, p_load_count)}
                             : std::nullopt);
        });
}

namespace
{
    /// Invokes a C objective and consumes its transferred Tensor handle on every exit.
    ///
    /// @param[in] p_callback Required synchronous objective callback.
    /// @param[in] p_results Borrowed results in caller order.
    /// @param[in] p_assembly Borrowed live assembly.
    /// @param[in,out] p_user_data Optional caller context.
    /// @return Retained scalar Tensor with the callback's graph.
    torch::Tensor objective(torchfea_objective_callback p_callback,
                            const std::vector<std::shared_ptr<torchfea::StaticResult>> &p_results,
                            const std::shared_ptr<torchfea::Assembly> &p_assembly,
                            void *p_user_data)
    {
        required(p_callback);
        std::vector<torchfea_handle_static_result> wrappers;
        wrappers.reserve(p_results.size());
        for (const auto &result : p_results)
        {
            wrappers.push_back({result, false});
        }
        std::vector<torchfea_handle_static_result *> handles;
        for (auto &wrapper : wrappers)
        {
            handles.push_back(&wrapper);
        }
        torchfea_handle_assembly assembly{p_assembly, false};
        torchfea_handle_tensor *output = nullptr;
        const auto status = p_callback(handles.data(), handles.size(), &assembly, p_user_data, &output);
        if (output && !output->m_owned)
        {
            throw ApiError(TORCHFEA_CALLBACK_ERROR, "An objective must transfer an owned Tensor handle.");
        }
        const std::unique_ptr<torchfea_handle_tensor> cleanup(output);
        check_callback(status);
        const auto result = tensor(output);
        if (result.numel() != 1)
        {
            throw ApiError(TORCHFEA_CALLBACK_ERROR, "The objective Tensor must have one element.");
        }
        return result.reshape({});
    }

    /// Invokes a C parameter mapping with temporary borrowed wrappers.
    ///
    /// @param[in] p_callback Required synchronous design callback.
    /// @param[in] p_assembly Retained assembly.
    /// @param[in] p_design_vars Native local differentiation leaf.
    /// @param[in,out] p_user_data Optional user context.
    void apply(torchfea_apply_callback p_callback,
               const std::shared_ptr<torchfea::Assembly> &p_assembly,
               const torch::Tensor &p_design_vars,
               void *p_user_data)
    {
        required(p_callback);
        torchfea_handle_assembly assembly{p_assembly, false};
        const torchfea_handle_tensor design{p_design_vars, false};
        check_callback(p_callback(&assembly, &design, p_user_data));
    }
}  // namespace

torchfea_status torchfea_function_StaticImplicitSolver_get_sensitivity(
    const torchfea_handle_static_implicit_solver *p_solver,
    const torchfea_handle_static_result *p_result,
    const torchfea_handle_tensor *p_design_vars,
    const torchfea_apply_callback p_apply,
    const torchfea_objective_callback p_objective,
    void *p_user_data,
    torchfea_handle_tensor **p_out_gradient)
{
    reset(p_out_gradient);
    return guard(
        [&]
        {
            required(p_out_gradient);
            required(p_apply);
            required(p_objective);
            const auto solver = object<torchfea::StaticImplicitSolver>(p_solver);
            if (!solver->m_assembly)
            {
                throw std::invalid_argument("The solver is not initialized.");
            }
            const auto state = value(p_result);
            const auto gradient = solver->get_sensitivity(
                *state,
                tensor(p_design_vars),
                [&](torchfea::Assembly &, const torch::Tensor &p_design)
                {
                    apply(p_apply, solver->m_assembly, p_design, p_user_data);
                },
                [&](torchfea::StaticResult &, torchfea::Assembly &)
                {
                    return objective(p_objective, {state}, solver->m_assembly, p_user_data);
                });
            *required(p_out_gradient) = new torchfea_handle_tensor{gradient};
        });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity(
    const torchfea_handle_static_implicit_solver *p_solver,
    const torchfea_handle_static_result *p_result,
    const torchfea_handle_tensor *p_design_vars,
    const char *const *p_load_names,
    const size_t p_load_count,
    const torchfea_apply_callback p_apply,
    const torchfea_objective_callback p_objective,
    void *p_user_data,
    torchfea_handle_tensor **p_out_gradient)
{
    reset(p_out_gradient);
    return guard(
        [&]
        {
            required(p_out_gradient);
            required(p_apply);
            required(p_objective);
            const auto solver = object<torchfea::StaticImplicitSolver>(p_solver);
            if (!solver->m_assembly)
            {
                throw std::invalid_argument("The solver is not initialized.");
            }
            const auto state = value(p_result);
            const auto gradient = solver->get_jacobian_sensitivity(
                *state,
                tensor(p_design_vars),
                names(p_load_names, p_load_count),
                [&](torchfea::Assembly &, const torch::Tensor &p_design)
                {
                    apply(p_apply, solver->m_assembly, p_design, p_user_data);
                },
                [&](torchfea::StaticResult &, torchfea::Assembly &)
                {
                    return objective(p_objective, {state}, solver->m_assembly, p_user_data);
                });
            *required(p_out_gradient) = new torchfea_handle_tensor{gradient};
        });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_jacobian_sensitivity_multistep(
    const torchfea_handle_static_implicit_solver *p_solver,
    const torchfea_handle_static_result *const *p_results,
    const size_t p_result_count,
    const torchfea_handle_tensor *p_design_vars,
    const char *const *p_load_names,
    const size_t p_load_count,
    const torchfea_apply_callback p_apply,
    const torchfea_objective_callback p_objective,
    void *p_user_data,
    torchfea_handle_tensor **p_out_gradient)
{
    reset(p_out_gradient);
    return guard(
        [&]
        {
            required(p_out_gradient);
            required(p_apply);
            required(p_objective);
            const auto solver = object<torchfea::StaticImplicitSolver>(p_solver);
            if (!solver->m_assembly || !p_result_count)
            {
                throw std::invalid_argument("An initialized solver and at least one result are required.");
            }
            std::vector<std::shared_ptr<torchfea::StaticResult>> states;
            std::vector<std::reference_wrapper<torchfea::StaticResult>> references;
            for (const auto handle : array(p_results, p_result_count))
            {
                const auto state = value(handle);
                if (std::find(states.begin(), states.end(), state) != states.end())
                {
                    throw std::invalid_argument("Multistep results must be distinct objects.");
                }
                states.push_back(state);
                references.emplace_back(*state);
            }
            const auto gradient = solver->get_jacobian_sensitivity_multistep(
                references,
                tensor(p_design_vars),
                names(p_load_names, p_load_count),
                [&](torchfea::Assembly &, const torch::Tensor &p_design)
                {
                    apply(p_apply, solver->m_assembly, p_design, p_user_data);
                },
                [&](const std::vector<std::reference_wrapper<torchfea::StaticResult>> &, torchfea::Assembly &)
                {
                    return objective(p_objective, states, solver->m_assembly, p_user_data);
                });
            *required(p_out_gradient) = new torchfea_handle_tensor{gradient};
        });
}

torchfea_status torchfea_function_StaticResult_prepare_autograd(const torchfea_handle_static_result *p_result,
                                                                torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            value(p_result)->m_GC = value(p_result)->m_GC.detach().clone().requires_grad_(true);
            *required(p_out_tensor) = new torchfea_handle_tensor{value(p_result)->m_GC};
        });
}

torchfea_status torchfea_function_StaticImplicitSolver_get_vjp(
    const torchfea_handle_static_implicit_solver *p_solver,
    const torchfea_handle_static_result *p_result,
    const torchfea_handle_tensor *p_objective,
    const torchfea_handle_tensor *const *p_inputs,
    const size_t p_input_count,
    const int p_retain_graph,
    const unsigned int p_derivative_order,
    torchfea_handle_tensor **p_out_gradients)
{
    if (p_out_gradients)
    {
        std::fill_n(p_out_gradients, p_input_count, nullptr);
    }
    return guard(
        [&]
        {
            required(p_out_gradients);
            required(p_out_gradients);
            if (p_derivative_order != 1)
            {
                throw ApiError(TORCHFEA_UNSUPPORTED,
                               "Implicit VJP supports first derivatives only; use the Jacobian sensitivity "
                               "callbacks for Jacobian objectives.");
            }
            if (!p_input_count)
            {
                throw std::invalid_argument("At least one VJP input is required.");
            }
            const auto solver = object<torchfea::StaticImplicitSolver>(p_solver);
            const auto state = value(p_result);
            if (!solver->m_assembly || !state->m_GC.requires_grad() || !state->m_converged)
            {
                throw std::invalid_argument(
                    "VJP requires an initialized solver and a converged result with prepared GC.");
            }
            const auto &loss = tensor(p_objective);
            if (loss.numel() != 1 || !loss.requires_grad())
            {
                throw std::invalid_argument("VJP objective must be a differentiable scalar.");
            }
            std::vector<torch::Tensor> inputs;
            for (const auto handle : array(p_inputs, p_input_count))
            {
                const auto input = tensor(handle);
                if (!input.requires_grad())
                {
                    throw std::invalid_argument("Every VJP input must require gradients.");
                }
                inputs.push_back(input);
            }
            if (state->m_work_conditions)
            {
                solver->m_assembly->set_work_conditions(*state->m_work_conditions);
            }
            const auto ldu = torch::autograd::grad({loss}, {state->m_GC}, {}, true, false, true)[0];
            const auto response = solver->get_stiffness_matrix(state->m_GC);
            // Solve the transposed system so the VJP remains correct for nonsymmetric tangents.
            const auto transposed_indices = response[1].flip({0});
            auto adjoint_solver = torchfea::SparseSolver::from_coo(
                transposed_indices, response[2].detach(), state->m_GC.numel());
            const auto adjoint = ldu.defined() ? adjoint_solver.solve(-ldu.detach()).to(state->m_GC)
                                               : torch::zeros_like(state->m_GC);
            const auto residual = solver->m_assembly->assemble_force({}, state->m_GC);
            const auto augmented = loss + (adjoint.detach() * residual).sum();
            const auto gradients =
                torch::autograd::grad({augmented}, inputs, {}, p_retain_graph != 0, false, true);
            std::vector<std::unique_ptr<torchfea_handle_tensor>> handles;
            for (size_t input_index = 0; input_index < inputs.size(); ++input_index)
            {
                handles.push_back(std::make_unique<torchfea_handle_tensor>(
                    gradients[input_index].defined() ? gradients[input_index].detach()
                                                     : torch::zeros_like(inputs[input_index])));
            }
            for (size_t input_index = 0; input_index < handles.size(); ++input_index)
            {
                p_out_gradients[input_index] = handles[input_index].release();
            }
        });
}

torchfea_status torchfea_function_SparseSolver_from_coo(const torchfea_handle_tensor *p_indices,
                                                        const torchfea_handle_tensor *p_values,
                                                        const int64_t p_size,
                                                        const char *p_backend,
                                                        torchfea_handle_sparse_solver **p_out_solver)
{
    reset(p_out_solver);
    return guard(
        [&]
        {
            required(p_out_solver);
            const auto solver = std::shared_ptr<torchfea::SparseSolver>(
                new torchfea::SparseSolver(torchfea::SparseSolver::from_coo(
                    tensor(p_indices), tensor(p_values), p_size, p_backend ? p_backend : "auto")));
            *required(p_out_solver) = new torchfea_handle_sparse_solver{solver};
        });
}

torchfea_status torchfea_function_SparseSolver_factorize(const torchfea_handle_sparse_solver *p_solver)
{
    return guard(
        [&]
        {
            value(p_solver)->factorize();
        });
}

torchfea_status torchfea_function_SparseSolver_get_backend(
    const torchfea_handle_sparse_solver *p_solver, char *p_buffer, const size_t p_capacity, size_t *p_required)
{
    return guard([&] { copy_string(value(p_solver)->get_backend(), p_buffer, p_capacity, p_required); });
}

torchfea_status torchfea_function_SparseSolver_pardiso_diagnostic(
    char *p_buffer, const size_t p_capacity, size_t *p_required)
{
    return guard([&] { copy_string(torchfea::SparseSolver::pardiso_diagnostic(), p_buffer, p_capacity, p_required); });
}

torchfea_status torchfea_function_SparseSolver_solve(const torchfea_handle_sparse_solver *p_solver,
                                                     const torchfea_handle_tensor *p_rhs,
                                                     const torchfea_handle_tensor *p_initial,
                                                     const double p_tolerance,
                                                     const int64_t p_maximum_iteration,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *required(p_out_tensor) = new torchfea_handle_tensor{value(p_solver)->solve(
                tensor(p_rhs), optional_tensor(p_initial), p_tolerance, p_maximum_iteration)};
        });
}

torchfea_status torchfea_function_Assembly_get_rgc_count(const torchfea_handle_assembly *p_assembly,
                                                         size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            required(p_out_count);
            *p_out_count = object<torchfea::Assembly>(p_assembly)->m_RGC_size.size();
        });
}

torchfea_status torchfea_function_Assembly_gc_to_rgc(const torchfea_handle_assembly *p_assembly,
                                                     const torchfea_handle_tensor *p_gc,
                                                     size_t p_block_count,
                                                     torchfea_handle_tensor **p_out_blocks)
{
    if (p_out_blocks)
    {
        std::fill_n(p_out_blocks, p_block_count, nullptr);
    }
    return guard(
        [&]
        {
            required(p_out_blocks);
            const auto assembly = object<torchfea::Assembly>(p_assembly);
            if (p_block_count != assembly->m_RGC_size.size())
            {
                throw std::invalid_argument("The RGC output count does not match the initialized assembly.");
            }
            const auto blocks = assembly->_GC2RGC(tensor(p_gc));
            std::vector<std::unique_ptr<torchfea_handle_tensor>> handles;
            for (const auto &block : blocks)
            {
                handles.push_back(std::make_unique<torchfea_handle_tensor>(block));
            }
            for (size_t block_index = 0; block_index < handles.size(); ++block_index)
            {
                p_out_blocks[block_index] = handles[block_index].release();
            }
        });
}

torchfea_status torchfea_function_Assembly_rgc_to_gc(const torchfea_handle_assembly *p_assembly,
                                                     const torchfea_handle_tensor *const *p_blocks,
                                                     size_t p_block_count,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            const auto assembly = object<torchfea::Assembly>(p_assembly);
            if (p_block_count != assembly->m_RGC_size.size())
            {
                throw std::invalid_argument("The RGC input count does not match the initialized assembly.");
            }
            std::vector<torch::Tensor> blocks;
            for (const auto handle : array(p_blocks, p_block_count))
            {
                blocks.push_back(tensor(handle));
            }
            *p_out_tensor = new torchfea_handle_tensor{assembly->_RGC2GC(blocks)};
        });
}

torchfea_status torchfea_function_BaseObj_get_rgc_index(const torchfea_handle_base_obj *p_object,
                                                        int64_t *p_out_index)
{
    reset(p_out_index);
    return guard(
        [&]
        {
            required(p_out_index);
            *p_out_index = object<torchfea::BaseObj>(p_object)->m_RGC_index;
        });
}

torchfea_status torchfea_function_BaseObj_get_index_start(const torchfea_handle_base_obj *p_object,
                                                          int64_t *p_out_index)
{
    reset(p_out_index);
    return guard(
        [&]
        {
            required(p_out_index);
            *p_out_index = object<torchfea::BaseObj>(p_object)->m_index_start;
        });
}

torchfea_status torchfea_function_Part_get_surface_count(const torchfea_handle_part *p_part,
                                                         const char *p_name,
                                                         size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            required(p_out_count);
            *p_out_count = object<torchfea::Part>(p_part)->m_surfaces.get_elements(required(p_name)).size();
        });
}

torchfea_status torchfea_function_Part_get_surface(const torchfea_handle_part *p_part,
                                                   const char *p_name,
                                                   size_t p_index,
                                                   torchfea_handle_base_surface **p_out_surface)
{
    reset(p_out_surface);
    return guard(
        [&]
        {
            required(p_out_surface);
            *p_out_surface = new torchfea_handle_base_surface{
                object<torchfea::Part>(p_part)->m_surfaces.get_elements(required(p_name)).at(p_index)};
        });
}

torchfea_status torchfea_function_StaticResult_get_total_time(const torchfea_handle_static_result *p_result,
                                                              double *p_out_seconds)
{
    reset(p_out_seconds);
    return guard(
        [&]
        {
            required(p_out_seconds);
            *p_out_seconds = value(p_result)->m_total_time;
        });
}

torchfea_status torchfea_function_Part_get_element_count(const torchfea_handle_part *p_part,
                                                         size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            required(p_out_count);
            *p_out_count = object<torchfea::Part>(p_part)->get_element_names().size();
        });
}

torchfea_status torchfea_function_Part_get_element_name(
    const torchfea_handle_part *p_part, size_t p_index, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    reset(p_required);
    return guard(
        [&]
        {
            copy_string(object<torchfea::Part>(p_part)->get_element_names().at(p_index),
                        p_buffer,
                        p_capacity,
                        p_required);
        });
}

torchfea_status torchfea_function_Part_get_node_set_count(const torchfea_handle_part *p_part,
                                                          size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            required(p_out_count);
            *p_out_count = object<torchfea::Part>(p_part)->get_node_set_names().size();
        });
}

torchfea_status torchfea_function_Part_get_node_set_name(
    const torchfea_handle_part *p_part, size_t p_index, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    reset(p_required);
    return guard(
        [&]
        {
            copy_string(object<torchfea::Part>(p_part)->get_node_set_names().at(p_index),
                        p_buffer,
                        p_capacity,
                        p_required);
        });
}

torchfea_status torchfea_function_Part_get_element_set_count(const torchfea_handle_part *p_part,
                                                             size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            required(p_out_count);
            *p_out_count = object<torchfea::Part>(p_part)->get_element_set_names().size();
        });
}

torchfea_status torchfea_function_Part_get_element_set_name(
    const torchfea_handle_part *p_part, size_t p_index, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    reset(p_required);
    return guard(
        [&]
        {
            copy_string(object<torchfea::Part>(p_part)->get_element_set_names().at(p_index),
                        p_buffer,
                        p_capacity,
                        p_required);
        });
}

torchfea_status torchfea_function_Part_get_surface_set_count(const torchfea_handle_part *p_part,
                                                             size_t *p_out_count)
{
    reset(p_out_count);
    return guard(
        [&]
        {
            required(p_out_count);
            *p_out_count = object<torchfea::Part>(p_part)->get_surface_set_names().size();
        });
}

torchfea_status torchfea_function_Part_get_surface_set_name(
    const torchfea_handle_part *p_part, size_t p_index, char *p_buffer, size_t p_capacity, size_t *p_required)
{
    reset(p_required);
    return guard(
        [&]
        {
            copy_string(object<torchfea::Part>(p_part)->get_surface_set_names().at(p_index),
                        p_buffer,
                        p_capacity,
                        p_required);
        });
}

torchfea_status torchfea_function_Part_get_exterior_surface(const torchfea_handle_part *p_part,
                                                            char *p_buffer,
                                                            size_t p_capacity,
                                                            size_t *p_required)
{
    reset(p_required);
    return guard(
        [&]
        {
            copy_string(object<torchfea::Part>(p_part)->get_exterior_surface(), p_buffer, p_capacity, p_required);
        });
}

torchfea_status torchfea_function_Part_set_exterior_surface(const torchfea_handle_part *p_part,
                                                            const char *p_name)
{
    return guard(
        [&]
        {
            object<torchfea::Part>(p_part)->set_exterior_surface(required(p_name));
        });
}

torchfea_status torchfea_function_BaseObj_get_enabled(const torchfea_handle_base_obj *p_object,
                                                      int *p_out_enabled)
{
    reset(p_out_enabled);
    return guard(
        [&]
        {
            required(p_out_enabled);
            const auto enabled = object<torchfea::BaseObj>(p_object)->m_enabled;
            *p_out_enabled = enabled ? static_cast<int>(*enabled) : -1;
        });
}

torchfea_status torchfea_function_Instance_get_part_name(const torchfea_handle_instance *p_instance,
                                                         char *p_buffer,
                                                         size_t p_capacity,
                                                         size_t *p_required)
{
    reset(p_required);
    return guard(
        [&]
        {
            copy_string(
                object<torchfea::Instance>(p_instance)->m_part_name, p_buffer, p_capacity, p_required);
        });
}

torchfea_status torchfea_function_Instance_get_part(const torchfea_handle_instance *p_instance,
                                                    torchfea_handle_part **p_out_part)
{
    reset(p_out_part);
    return guard(
        [&]
        {
            required(p_out_part);
            const auto part = object<torchfea::Instance>(p_instance)->m_part;
            if (!part)
            {
                throw std::logic_error("Initialize the assembly before querying the linked part.");
            }
            *p_out_part = new torchfea_handle_part{part};
        });
}

torchfea_status torchfea_function_Instance_get_translation(const torchfea_handle_instance *p_object,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor = new torchfea_handle_tensor{object<torchfea::Instance>(p_object)->get_translation()};
        });
}

torchfea_status torchfea_function_Instance_get_rotation(const torchfea_handle_instance *p_object,
                                                        torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor = new torchfea_handle_tensor{object<torchfea::Instance>(p_object)->get_rotation()};
        });
}

torchfea_status torchfea_function_Instance_get_rotation_matrix(const torchfea_handle_instance *p_object,
                                                               torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor =
                new torchfea_handle_tensor{object<torchfea::Instance>(p_object)->get_rotation_matrix()};
        });
}

torchfea_status torchfea_function_BaseElement_get_element_labels(const torchfea_handle_base_element *p_object,
                                                                 torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor =
                new torchfea_handle_tensor{object<torchfea::BaseElement>(p_object)->get_element_labels()};
        });
}

torchfea_status torchfea_function_BaseElement_get_connectivity(const torchfea_handle_base_element *p_object,
                                                               torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor =
                new torchfea_handle_tensor{object<torchfea::BaseElement>(p_object)->get_connectivity()};
        });
}

torchfea_status torchfea_function_BaseElement_get_gaussian_weights(
    const torchfea_handle_base_element *p_object, torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor =
                new torchfea_handle_tensor{object<torchfea::BaseElement>(p_object)->get_gaussian_weights()};
        });
}

torchfea_status torchfea_function_BaseElement_get_gaussian_points(
    const torchfea_handle_base_element *p_object,
    const torchfea_handle_tensor *p_nodes,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor = new torchfea_handle_tensor{
                object<torchfea::BaseElement>(p_object)->get_gaussian_points(tensor(p_nodes))};
        });
}

torchfea_status torchfea_function_Element3D_get_deformation_gradient(
    const torchfea_handle_element_3d *p_object,
    const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor = new torchfea_handle_tensor{
                object<torchfea::Element3D>(p_object)->get_deformation_gradient(tensor(p_displacement))};
        });
}

torchfea_status torchfea_function_Element3D_get_strain_energy_density(
    const torchfea_handle_element_3d *p_object,
    const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor = new torchfea_handle_tensor{
                object<torchfea::Element3D>(p_object)->get_potential_energy_density(tensor(p_displacement))};
        });
}

torchfea_status torchfea_function_Element3D_get_first_piola_stress(
    const torchfea_handle_element_3d *p_object,
    const torchfea_handle_tensor *p_displacement,
    torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor = new torchfea_handle_tensor{
                object<torchfea::Element3D>(p_object)->get_first_piola_stress(tensor(p_displacement))};
        });
}

torchfea_status torchfea_function_Element3D_get_cauchy_stress(const torchfea_handle_element_3d *p_object,
                                                              const torchfea_handle_tensor *p_displacement,
                                                              torchfea_handle_tensor **p_out_tensor)
{
    reset(p_out_tensor);
    return guard(
        [&]
        {
            required(p_out_tensor);
            *p_out_tensor = new torchfea_handle_tensor{
                object<torchfea::Element3D>(p_object)->get_cauchy_stress(tensor(p_displacement))};
        });
}
