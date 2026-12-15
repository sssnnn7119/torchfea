#pragma once

#include <torch/types.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace torchfea::archive
{
    /// Counts one open record and restores the depth on return or exception.
    class Record
    {
    public:
        /// Enters a nested record.
        /// @param[in,out] p_depth Number of open records in this reader or writer.
        explicit Record(size_t &p_depth) : m_depth(p_depth)
        {
            TORCH_CHECK(this->m_depth < 64, "Excessive archive nesting.");
            ++this->m_depth;
        }

        /// Keeps the depth change local to one scope.
        Record(const Record &) = delete;

        /// Leaves the current record.
        ~Record() { --this->m_depth; }

    private:
        size_t &m_depth; ///< Depth owned by the current reader or writer.
    };

    /// Encodes a single compressed archive member in little-endian field order.
    struct Writer
    {
        std::string m_data; ///< Encoded bytes, owned until the ZIP archive is closed.

        /// Writes the concrete type tag and tracks nested records until serialize returns.
        /// @param[in] p_type Stable name supplied by the concrete record.
        /// @return Scope covering this record's fields.
        [[nodiscard]] Record begin_record(std::string_view p_type);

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
        /// @param[in] p_values Ordered integer indices.
        void indices(const std::vector<int64_t> &p_values);

        /// Appends an optional floating tensor with its shape and dtype to the current archive member.
        ///
        /// @param[in] p_value Optional floating tensor saved in contiguous CPU order.
        void tensor(const torch::Tensor &p_value);

        /// Writes each child record through its own serialization interface.
        /// @param[in] p_items Named records in archive order.
        void named(const auto &p_items)
        {
            this->named(p_items, [&](const auto &, const auto &p_item) { p_item.serialize(*this); });
        }

        /// Encodes a collection with a caller-selected record writer.
        /// @param[in] p_items Named records in archive order.
        /// @param[in] p_write Writes one record given its key and value.
        void named(const auto &p_items, const auto &p_write)
        {
            this->integer(p_items.size());
            for (const auto &[name, value] : p_items)
            {
                TORCH_CHECK(value, "Missing archive record: ", name);
                this->text(name);
                p_write(name, *value);
            }
        }

        /// Writes named index lists.
        /// @param[in] p_items Local indices grouped by name.
        void named_indices(const std::map<std::string, std::vector<int64_t>> &p_items);

    private:
        size_t m_depth = 0; ///< Number of open tagged records.
    };

    /// Decodes a member of an open archive held in memory.
    class Reader
    {
    public:
        /// Starts decoding at the first byte of a member. The caller must keep the backing bytes alive.
        ///
        /// @param[in] p_data Member bytes owned by the caller.
        explicit Reader(std::string_view p_data) : m_data(p_data) {}

        /// @return Scope tracking the depth of one nested record.
        [[nodiscard]] Record begin_record() { return Record(this->m_depth); }

        /// Reads one tagged record through its family's registered field reader.
        /// @param[in] p_registry Readers indexed by the persistent names of this family.
        /// @return Concrete record, or an empty pointer for an unknown name.
        auto read(const auto &p_registry)
        {
            const auto record = this->begin_record();
            const auto entry = p_registry.find(this->text());
            return entry == p_registry.end() ? nullptr : entry->second(*this);
        }

        /// Restores named records until the collection ends or a type is unknown.
        /// @tparam T Interface that reads a single record.
        /// @param[out] p_items Destination map.
        /// @return True when all records were restored.
        template <class T> bool named(std::map<std::string, std::shared_ptr<const T>> &p_items)
        {
            for (auto n = this->count(); n; --n)
            {
                const auto name = this->text();
                TORCH_CHECK(!name.empty(), "Empty archive key.");
                auto value = T::deserialize(*this);
                if (!value)
                {
                    return false;
                }
                TORCH_CHECK(p_items.emplace(name, std::move(value)).second, "Duplicate archive key: ", name);
            }
            return true;
        }

        /// Reads named index lists.
        /// @param[out] p_items Destination map in local row order.
        void named_indices(std::map<std::string, std::vector<int64_t>> &p_items);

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
        /// @return Ordered integer indices.
        std::vector<int64_t> indices();

        /// Reads an optional floating tensor with its shape and dtype and advances to the next field.
        ///
        /// @return Detached CPU tensor, undefined for an omitted input.
        torch::Tensor tensor();

        /// Checks that every byte of this member has been consumed.
        void finish() const;

    private:
        std::string_view m_data; ///< Unread suffix of the member.
        size_t m_depth = 0;      ///< Number of open tagged records.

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
} // namespace torchfea::archive
