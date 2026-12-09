#pragma once

#include <torchfea.h>
#include <torch/types.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace torchfea::cpp
{
    /// Reports a failed public C API operation without discarding its diagnostic.
    class Error : public std::runtime_error
    {
    public:
        /// Stores a C API failure and its diagnostic.
        ///
        /// @param[in] p_status Failed C API status.
        /// @param[in] p_message Diagnostic copied before any cleanup operation.
        Error(torchfea_status p_status, const std::string &p_message);
        /// Returns the original C API failure code.
        ///
        /// @return Nonzero C API status.
        torchfea_status status() const noexcept;

    private:
        /// Original C API failure code.
        torchfea_status m_status;
    };
}  // namespace torchfea::cpp

namespace torchfea::cpp::detail
{
    /// Marks transfer of one owned C wrapper into a C++ object.
    struct Adopt
    {
    };

    /// Throws Error immediately, before cleanup can clear the C API diagnostic.
    ///
    /// @param[in] p_status Status returned by the immediately preceding C API call.
    void check(torchfea_status p_status);

    /// Shares one owned C wrapper among value-semantic C++ object references.
    ///
    /// @tparam T Opaque C handle type.
    /// @tparam Destroy Function releasing the owned C wrapper.
    template <class T, torchfea_status (*Destroy)(T *)>
    class Handle
    {
    public:
        /// Returns a borrowed C wrapper for public C API interoperability.
        ///
        /// @return Live borrowed handle; throws after close or move.
        T *native_handle() const
        {
            if (!this->m_handle)
            {
                throw Error(TORCHFEA_INVALID_ARGUMENT, "The object is closed or moved from.");
            }
            return this->m_handle.get();
        }
        /// Releases this reference; other C++ copies and model registrations remain valid.
        void close() noexcept
        {
            this->m_handle.reset();
        }
        /// Tests whether this C++ reference owns a live wrapper.
        ///
        /// @return False after close or move.
        bool is_open() const noexcept
        {
            return static_cast<bool>(this->m_handle);
        }

    protected:
        /// Adopts an owned C wrapper; allocation failure also releases the wrapper.
        ///
        /// @param[in] p_adopt Ownership-transfer tag.
        /// @param[in] p_handle Required owned C wrapper.
        Handle(Adopt p_adopt, T *p_handle)
            : m_handle(p_handle,
                       [](T *p_value) noexcept
                       {
                           Destroy(p_value);
                       })
        {
            (void)p_adopt;
            if (!p_handle)
            {
                throw Error(TORCHFEA_INVALID_ARGUMENT, "Cannot adopt a null object handle.");
            }
        }

    private:
        /// Shared ownership of the wrapper, independently of the native model's shared ownership.
        std::shared_ptr<T> m_handle;
    };

    /// Retains a caller Tensor through the shared LibTorch runtime without copying its data or graph.
    class TensorArgument
    {
    public:
        /// Imports a live Tensor, or represents an omitted optional Tensor.
        ///
        /// @param[in] p_tensor Live Tensor; undefined maps to NULL.
        explicit TensorArgument(const torch::Tensor &p_tensor);
        /// Releases the temporary C wrapper.
        ~TensorArgument();
        TensorArgument(const TensorArgument &) = delete;
        TensorArgument &operator=(const TensorArgument &) = delete;
        /// Transfers ownership of the temporary wrapper.
        ///
        /// @param[in,out] p_other Wrapper whose handle is transferred.
        TensorArgument(TensorArgument &&p_other) noexcept;
        /// Returns a borrowed temporary wrapper.
        ///
        /// @return C Tensor handle, or NULL for an undefined Tensor.
        const torchfea_handle_tensor *get() const noexcept;
        /// Transfers the owned wrapper to an objective callback's output.
        ///
        /// @return Owned handle; this object becomes empty.
        torchfea_handle_tensor *release() noexcept;

    private:
        /// Owned temporary C Tensor wrapper.
        torchfea_handle_tensor *m_handle = nullptr;
    };

    /// Releases an owned Tensor output even if conversion or a later output fails.
    class TensorOutput
    {
    public:
        /// Starts with an empty C output slot.
        TensorOutput() = default;
        /// Releases any owned C Tensor output.
        ~TensorOutput();
        TensorOutput(const TensorOutput &) = delete;
        TensorOutput &operator=(const TensorOutput &) = delete;
        /// Transfers the owned output slot.
        ///
        /// @param[in,out] p_other Output whose wrapper is transferred.
        TensorOutput(TensorOutput &&p_other) noexcept;
        /// Returns the writable output slot for a public C API call.
        ///
        /// @return Address of the owned handle slot.
        torchfea_handle_tensor **address() noexcept;
        /// Retains the output Tensor in the shared LibTorch runtime.
        ///
        /// @return Live Tensor sharing storage and graph with the native output.
        torch::Tensor value() const;

    private:
        /// Owned C Tensor output, initially NULL.
        torchfea_handle_tensor *m_handle = nullptr;
    };

    /// Retains an ordered collection of input Tensor handles for one synchronous call.
    class TensorArguments
    {
    public:
        /// Imports an ordered collection without copying Tensor storage or graphs.
        ///
        /// @param[in] p_tensors Input Tensors in caller order.
        explicit TensorArguments(const std::vector<torch::Tensor> &p_tensors);
        /// Returns the borrowed C handle array.
        ///
        /// @return Array valid until this object is destroyed.
        const torchfea_handle_tensor *const *data() const noexcept;

    private:
        /// Temporary wrappers retaining all input Tensors.
        std::vector<TensorArgument> m_arguments;
        /// Borrowed pointers into m_arguments in caller order.
        std::vector<const torchfea_handle_tensor *> m_handles;
    };

    /// Retains a borrowed C Tensor in the shared LibTorch runtime.
    ///
    /// @param[in] p_handle Live borrowed C Tensor wrapper.
    /// @return Tensor retaining shared storage and autograd history.
    torch::Tensor tensor(const torchfea_handle_tensor *p_handle);

    /// Performs the C API size-query and string-copy protocol.
    ///
    /// @tparam Function Synchronous callable accepting buffer, capacity and required-size arguments.
    /// @param[in] p_function C API operation with its object and query inputs already bound.
    /// @return Independent UTF-8 string.
    template <class Function>
    std::string read_string(const Function &p_function)
    {
        size_t required = 0;
        check(p_function(nullptr, 0, &required));
        std::vector<char> buffer(required);
        check(p_function(buffer.data(), buffer.size(), &required));
        return buffer.empty() ? std::string{} : std::string(buffer.data());
    }

    /// Borrows string storage for one synchronous C API call.
    ///
    /// @param[in] p_values UTF-8 strings whose storage must outlive the call.
    /// @return Array of borrowed NUL-terminated pointers in caller order.
    std::vector<const char *> strings(const std::vector<std::string> &p_values);
}  // namespace torchfea::cpp::detail
