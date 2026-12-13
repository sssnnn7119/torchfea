#pragma once

#include <torch/types.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace torchfea
{
    struct WorkCondition;
}

namespace torchfea::archive
{
    /// Encodes a single compressed archive member in little-endian field order.
    struct Writer
    {
        std::string m_data; ///< Encoded bytes, owned until the ZIP archive is closed.

        /// Appends a signed 64-bit integer to the current archive member.
        ///
        /// @param[in] p_value Signed 64-bit field.
        void integer(int64_t p_value);

        /// Appends a double-precision scalar to the current archive member.
        ///
        /// @param[in] p_value Double-precision field.
        void real(double p_value);

        /// Appends a length-prefixed string to the current archive member.
        ///
        /// @param[in] p_value Length-prefixed name or type tag.
        void text(std::string_view p_value);

        /// Appends a length-prefixed sequence of indices to the current archive member.
        ///
        /// @param[in] p_values Connectivity, shape or set membership.
        void indices(const std::vector<int64_t> &p_values);

        /// Appends an optional floating tensor with its shape and dtype to the current archive member.
        ///
        /// @param[in] p_value Optional floating tensor saved in contiguous CPU order.
        void tensor(const torch::Tensor &p_value);

        /// Writes the names and values of an ordered collection.
        /// @param[in] p_items Named values owned by a definition or work condition.
        /// @param[in] p_write Encoder for a single value.
        void named(const auto &p_items, const auto &p_write)
        {
            this->integer(p_items.size());
            for (const auto &[name, value] : p_items)
            {
                if constexpr (requires { value.get(); })
                {
                    TORCH_CHECK(value, "Missing archive record: ", name);
                }
                this->text(name);
                p_write(value);
            }
        }

        /// Appends a work condition and its named load parameters to the current archive member.
        ///
        /// @param[in] p_step Target parameters without a solution.
        void condition(const WorkCondition &p_step);

    private:
        template <class> friend class TypeTable;
        size_t m_depth = 0; ///< Nested record count, including decorated material laws.
    };

    /// Decodes a member of an open archive held in memory.
    class Reader
    {
    public:
        /// Starts decoding at the first byte of a member. The caller must keep the backing bytes alive.
        ///
        /// @param[in] p_data Member bytes owned by the caller.
        explicit Reader(std::string_view p_data) : m_data(p_data) {}

        /// Restores an ordered collection while checking for duplicate archive keys.
        /// @param[out] p_items Destination map.
        /// @param[in] p_read Decoder for one value.
        void named(auto &p_items, const auto &p_read)
        {
            for (auto n = this->count(); n; --n)
            {
                const auto name = this->text();
                TORCH_CHECK(!name.empty(), "Empty archive key.");
                TORCH_CHECK(p_items.emplace(name, p_read()).second, "Duplicate archive key: ", name);
            }
        }

        /// Reads a signed 64-bit integer and advances to the next field.
        ///
        /// @return Signed 64-bit field.
        int64_t integer();

        /// Reads a double-precision scalar and advances to the next field.
        ///
        /// @return Double-precision field.
        double real();

        /// Reads a length prefix and checks it against the remaining bytes before allocation.
        ///
        /// @return Length bounded by the remaining member size.
        size_t count();

        /// Reads a length-prefixed string and advances to the next field.
        ///
        /// @return Decoded name or type tag.
        std::string text();

        /// Reads a length-prefixed sequence of indices and advances to the next field.
        ///
        /// @return Connectivity, shape or set membership.
        std::vector<int64_t> indices();

        /// Reads an optional floating tensor with its shape and dtype and advances to the next field.
        ///
        /// @return Detached CPU tensor, undefined for an omitted input.
        torch::Tensor tensor();

        /// Reads a work condition and its named load parameters and advances to the next field.
        ///
        /// @return Target parameters for one named step.
        WorkCondition condition();

        /// Checks that every byte of this member has been consumed.
        void finish() const;

    private:
        std::string_view m_data; ///< Unread suffix of the member.
        template <class> friend class TypeTable;
        size_t m_depth = 0; ///< Nested record count, including decorated material laws.

        /// Advances the reader by the requested length and rejects truncated member data.
        ///
        /// @param[in] p_bytes Required byte count.
        /// @return Next bytes after a bounds check.
        std::string_view _take(size_t p_bytes);
    };

    /// Stores the named binary records as compressed members of a ZIP archive.
    ///
    /// @param[in] p_path Destination file.
    /// @param[in] p_members Named records, including the format identifier.
    void save(const std::filesystem::path &p_path, const std::map<std::string, std::string_view> &p_members);

    /// Checks the archive format and extracts the requested members into independent buffers.
    ///
    /// @param[in] p_path Existing ZIP file.
    /// @param[in] p_format Required archive kind and version.
    /// @param[in] p_names Required record names.
    /// @return Decompressed records.
    std::map<std::string, std::string> load(const std::filesystem::path &p_path, std::string_view p_format,
                                           const std::vector<std::string> &p_names);
}  // namespace torchfea::archive
