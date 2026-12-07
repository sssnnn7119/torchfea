#pragma once
#include "torchfea.h"
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct zip;

namespace torchfea
{
    /// JSON value tree and referenced array buffers borrowed until the write returns.
    struct ArchiveRecordInput
    {
        std::string_view m_document;
        std::span<const torchfea_bytes> m_arrays;
    };
    /// Reads named NumPy entries and writes them as one NPZ transaction.
    class Archive
    {
      public:
        using Fields = std::map<std::string, std::string>;

        /// Opens a single readable snapshot of an existing NPZ file.
        /// @param[in] p_path Path to the NPZ file.
        explicit Archive(const std::filesystem::path &p_path);

        /// Tests whether the archive contains a named entry.
        /// @param[in] p_name Entry name without the .npy extension.
        /// @return Whether the entry exists.
        bool contains(const std::string &p_name) const;
        /// Reads the raw payload of a NumPy entry.
        /// @param[in] p_name Entry name without the .npy extension.
        /// @return Owned payload bytes.
        std::string read_bytes(const std::string &p_name) const;
        /// Reads a contiguous numeric array in native storage order.
        /// @param[in] p_name Entry name without the .npy extension.
        /// @return Decoded numeric values.
        template <class Value> std::vector<Value> read_array(const std::string &p_name) const;
        /// Reads a numeric NumPy scalar.
        /// @param[in] p_name Entry name without the .npy extension.
        /// @return Decoded scalar.
        template <class Value> Value read_scalar(const std::string &p_name) const;
        /// Reads the structured record and its buffers.
        /// @return Descriptor followed by raw arrays. Empty when the record is absent.
        std::vector<std::string> read_record() const;
        /// Reads the source snapshot embedded in a model archive.
        /// @return Native source snapshot bytes when present.
        std::optional<std::string> read_source() const;

        /// Encodes a byte string as a NumPy uint8 array.
        /// @param[in] p_bytes Raw payload.
        /// @return Encoded NumPy entry.
        static std::string encode_bytes(std::string_view p_bytes);
        /// Encodes a contiguous numeric array in native storage order.
        /// @param[in] p_values Contiguous scalars or Cartesian points.
        /// @return Encoded NumPy entry.
        template <class Value> static std::string encode_array(std::span<const Value> p_values);
        /// Encodes a NumPy scalar.
        /// @param[in] p_value Scalar value.
        /// @return Encoded NumPy entry.
        template <class Value> static std::string encode_scalar(Value p_value);
        /// Commits named NumPy entries and optional metadata together.
        /// @param[in] p_path Output archive path.
        /// @param[in] p_fields Owned NumPy entries keyed by name without the .npy extension.
        /// @param[in] p_record Optional versioned descriptor and borrowed buffers.
        static void write(const std::filesystem::path &p_path, Fields p_fields,
                          const std::optional<ArchiveRecordInput> &p_record = std::nullopt);
      private:
        std::unique_ptr<zip, void (*)(zip *)> m_archive;

        struct Entry
        {
            std::string m_header;
            std::string m_bytes;
        };

        /// Reads an entry with its NumPy header for format validation.
        /// @param[in] p_name Entry name without the .npy extension.
        /// @return Owned header and payload.
        Entry read_entry(const std::string &p_name) const;
        /// Validates a NumPy numeric entry and copies its payload in native order.
        /// @param[in] p_name Entry name without the .npy extension.
        /// @param[in] p_scalar Whether to require a scalar shape.
        /// @return Decoded numeric values.
        template <class Value> std::vector<Value> read_values(const std::string &p_name, bool p_scalar) const;
    };
} // namespace torchfea
