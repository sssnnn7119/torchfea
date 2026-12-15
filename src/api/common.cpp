#include "common.h"

#include "logging.h"

#include <cstdio>

namespace torchfea::detail
{
    // Error reporting must also work when memory allocation fails.
    thread_local char last_error[4096]{};

    torchfea_status fail(const torchfea_status p_status, const char *p_message) noexcept
    {
        std::snprintf(last_error, sizeof(last_error), "%s", p_message);
        return p_status;
    }

    void require(const bool p_valid, const char *p_message)
    {
        if (!p_valid)
        {
            throw std::invalid_argument(p_message);
        }
    }

    const char *name(const char *p_name)
    {
        require(p_name && *p_name, "Expected a nonempty name or path.");
        return p_name;
    }

    std::filesystem::path path(const char *p_path)
    {
        const std::string_view text(name(p_path));
        return std::filesystem::path(std::u8string(text.begin(), text.end()));
    }

    std::vector<std::string> names(const char *const *p_names, const size_t p_count)
    {
        require(p_names || !p_count, "Missing name array.");
        std::vector<std::string> result;
        for (size_t i = 0; i < p_count; ++i)
        {
            result.emplace_back(name(p_names[i]));
        }
        return result;
    }

    const torch::Tensor &tensor(const torchfea_handle_tensor *p_tensor)
    {
        return required(p_tensor).m_value;
    }

    const torch::Tensor &deformation_gradients(const torchfea_handle_tensor *p_F)
    {
        const auto &F = tensor(p_F);
        require(F.layout() == torch::kStrided && F.is_floating_point() && F.dim() == 4 && F.size(2) == 3 &&
                    F.size(3) == 3,
                "Expected floating-point deformation gradients [row,q,3,3].");
        return F;
    }

    torchfea_handle_tensor *owned(torch::Tensor p_value)
    {
        require(p_value.defined(), "No tensor is available for this state.");
        return new torchfea_handle_tensor{std::move(p_value)};
    }

    std::vector<int64_t> indices(const int64_t *p_data, const size_t p_count)
    {
        require(p_count <= std::vector<int64_t>().max_size(), "Index count exceeds container capacity.");
        if (!p_count)
        {
            return {};
        }
        require(p_data, "Missing index data.");
        return {p_data, p_data + p_count};
    }

    torch::Tensor displacements(const torchfea::AssemblyMember &p_member, const torchfea_handle_tensor *p_rgc,
                                const bool p_evaluate)
    {
        const auto owner = p_member.get_parent().lock();
        require(owner && (!p_evaluate || owner->is_prepared()), "Call Assembly_prepare before numerical evaluation.");
        const auto &rgc = tensor(p_rgc);
        require(rgc.layout() == torch::kStrided && rgc.dim() == 1 && rgc.scalar_type() == torch::kDouble &&
                    static_cast<uint64_t>(rgc.numel()) == owner->get_num_rgc_dofs(),
                "Expected a flat float64 RGC vector for the entire assembly.");
        return rgc.to(p_member.get_device());
    }
} // namespace torchfea::detail

using namespace torchfea::detail;

extern "C"
{
const char *torchfea_function_Error_get_last_error(void)
{
    return last_error;
}

torchfea_status torchfea_function_Logging_enable_logging(const torchfea_log_level p_level, const char *p_path,
                                                         const torchfea_log_level p_file_level)
{
    return invoke_api(
        [&]
        {
            require(p_level >= TORCHFEA_LOG_DEBUG && p_level <= TORCHFEA_LOG_ERROR &&
                        p_file_level >= TORCHFEA_LOG_DEBUG && p_file_level <= TORCHFEA_LOG_ERROR,
                    "Invalid logging level.");
            std::optional<std::filesystem::path> file;
            if (p_path)
            {
                file = path(p_path);
                if (file->has_parent_path())
                {
                    std::filesystem::create_directories(file->parent_path());
                }
            }
            torchfea::enable_logging(static_cast<torchfea::LogLevel>(p_level), file,
                                     static_cast<torchfea::LogLevel>(p_file_level));
        });
}
} // extern "C"
