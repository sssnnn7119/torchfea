#pragma once

#include "assembly/work_condition.h"

#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace torchfea::archive
{
    /// Encodes a single compressed archive member in little-endian field order.
    struct Writer
    {
        std::string m_data; ///< Encoded bytes, owned until the ZIP archive is closed.

        /// @param[in] p_value Signed 64-bit field.
        void integer(int64_t p_value);
        /// @param[in] p_value Double-precision field.
        void real(double p_value);
        /// @param[in] p_value Length-prefixed name or type tag.
        void text(std::string_view p_value);
        /// @param[in] p_values Connectivity, shape or set membership.
        void indices(const std::vector<int64_t> &p_values);
        /// @param[in] p_value Optional floating tensor saved in contiguous CPU order.
        void tensor(const torch::Tensor &p_value);
        /// @param[in] p_step Target parameters without a solution.
        void condition(const WorkCondition &p_step);
    };

    /// Decodes a member of an open archive held in memory.
    class Reader
    {
    public:
        /// @param[in] p_data Member bytes owned by the caller.
        explicit Reader(std::string_view p_data) : m_data(p_data) {}

        /// @return Signed 64-bit field.
        int64_t integer();
        /// @return Double-precision field.
        double real();
        /// @return Length bounded by the remaining member size.
        size_t count();
        /// @return Decoded name or type tag.
        std::string text();
        /// @return Connectivity, shape or set membership.
        std::vector<int64_t> indices();
        /// @return Detached CPU tensor, undefined for an omitted input.
        torch::Tensor tensor();
        /// @return Target parameters for one named step.
        WorkCondition condition();
        /// Checks that every byte of this member has been consumed.
        void finish() const;

    private:
        std::string_view m_data; ///< Unread suffix of the member.

        /// @param[in] p_bytes Required byte count.
        /// @return Next bytes after a bounds check.
        std::string_view _take(size_t p_bytes);
    };

    /// @param[in] p_path Destination file.
    /// @param[in] p_members Named records, including the format identifier.
    void save(const std::filesystem::path &p_path, const std::map<std::string, std::string_view> &p_members);

    /// @param[in] p_path Existing ZIP file.
    /// @param[in] p_format Expected archive kind and version.
    /// @param[in] p_names Required record names.
    /// @return Verified, decompressed records.
    std::map<std::string, std::string> load(const std::filesystem::path &p_path, std::string_view p_format,
                                           const std::vector<std::string> &p_names);
}  // namespace torchfea::archive
