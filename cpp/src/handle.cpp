#include "torchfea/detail/handle.h"

namespace torchfea::cpp
{
    Error::Error(const torchfea_status p_status, const std::string &p_message)
        : std::runtime_error(p_message), m_status(p_status)
    {
    }

    torchfea_status Error::status() const noexcept
    {
        return this->m_status;
    }
}  // namespace torchfea::cpp

namespace torchfea::cpp::detail
{
    void check(const torchfea_status p_status)
    {
        if (p_status != TORCHFEA_OK)
        {
            throw Error(p_status, torchfea_function_Runtime_get_last_error());
        }
    }

    TensorArgument::TensorArgument(const torch::Tensor &p_tensor)
    {
        if (p_tensor.defined())
        {
            check(torchfea_function_Tensor_from_libtorch(&p_tensor, &this->m_handle));
        }
    }

    TensorArgument::~TensorArgument()
    {
        torchfea_destroy_tensor(this->m_handle);
    }

    TensorArgument::TensorArgument(TensorArgument &&p_other) noexcept
        : m_handle(std::exchange(p_other.m_handle, nullptr))
    {
    }

    const torchfea_handle_tensor *TensorArgument::get() const noexcept
    {
        return this->m_handle;
    }

    torchfea_handle_tensor *TensorArgument::release() noexcept
    {
        return std::exchange(this->m_handle, nullptr);
    }

    TensorOutput::~TensorOutput()
    {
        torchfea_destroy_tensor(this->m_handle);
    }

    TensorOutput::TensorOutput(TensorOutput &&p_other) noexcept
        : m_handle(std::exchange(p_other.m_handle, nullptr))
    {
    }

    torchfea_handle_tensor **TensorOutput::address() noexcept
    {
        return &this->m_handle;
    }

    torch::Tensor TensorOutput::value() const
    {
        return tensor(this->m_handle);
    }

    TensorArguments::TensorArguments(const std::vector<torch::Tensor> &p_tensors)
    {
        this->m_arguments.reserve(p_tensors.size());
        this->m_handles.reserve(p_tensors.size());
        for (const auto &value : p_tensors)
        {
            this->m_arguments.emplace_back(value);
            this->m_handles.push_back(this->m_arguments.back().get());
        }
    }

    const torchfea_handle_tensor *const *TensorArguments::data() const noexcept
    {
        return this->m_handles.data();
    }

    torch::Tensor tensor(const torchfea_handle_tensor *p_handle)
    {
        torch::Tensor value;
        check(torchfea_function_Tensor_to_libtorch(p_handle, &value));
        return value;
    }

    std::vector<const char *> strings(const std::vector<std::string> &p_values)
    {
        std::vector<const char *> result;
        result.reserve(p_values.size());
        for (const auto &value : p_values)
        {
            result.push_back(value.c_str());
        }
        return result;
    }
}  // namespace torchfea::cpp::detail
