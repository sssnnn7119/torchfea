#include "io/archive.h"
#include "types/coordinates.h"
#include <zip.h>
#include <nlohmann/json.hpp>
#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace torchfea
{
    namespace
    {
        /// Encodes a NumPy array with a version-one header.
        /// @param[in] p_dtype NumPy descriptor including byte order.
        /// @param[in] p_shape Shape tuple contents, in row-major order.
        /// @param[in] p_bytes Raw array payload.
        /// @return Encoded NPY record.
        std::string npy(std::string_view p_dtype, std::string p_shape, std::string_view p_bytes)
        {
            std::string header = "{'descr': '" + std::string(p_dtype) +
                                 "', 'fortran_order': False, 'shape': (" + p_shape + "), }";
            header.append((64 - (11 + header.size()) % 64) % 64, ' ');
            header += '\n';
            std::string result = "\x93NUMPY\x01";
            result.push_back(0);
            result.push_back(static_cast<char>(header.size() % 256));
            result.push_back(static_cast<char>(header.size() / 256));
            result.reserve(result.size() + header.size() + p_bytes.size());
            result.append(header);
            result.append(p_bytes);
            return result;
        }
        /// Returns the native NumPy dtype for a numeric entry.
        /// @return NumPy dtype descriptor including byte order.
        template <class Value> std::string numeric_dtype()
        {
            return std::string(std::endian::native == std::endian::little ? "<" : ">") +
                   (std::is_same_v<Value, int32_t> ? "i4" : "f8");
        }

        /// Returns the shape of a contiguous scalar array or an array of Cartesian points.
        /// @param[in] p_count Number of values or points.
        /// @return NumPy shape tuple contents.
        template <class Value> std::string numeric_shape(size_t p_count)
        {
            return std::to_string(p_count) + (std::is_same_v<Value, Point> ? ", 3" : ",");
        }

        /// Encodes contiguous native numeric storage in a NumPy entry.
        /// @param[in] p_values Numeric data in storage order.
        /// @param[in] p_shape NumPy shape tuple contents.
        /// @return Encoded NumPy entry.
        template <class Value> std::string encode_numeric(std::span<const Value> p_values, std::string p_shape)
        {
            const auto bytes = std::as_bytes(p_values);
            const auto payload =
                bytes.empty() ? std::string_view{}
                              : std::string_view(reinterpret_cast<const char *>(bytes.data()), bytes.size());
            return npy(numeric_dtype<Value>(), std::move(p_shape), payload);
        }

        /// Encodes the versioned descriptor and its raw arrays as portable NPZ fields.
        /// @param[in,out] p_fields Entries to publish in this archive.
        /// @param[in] p_record Caller-owned definition tree and numerical arrays.
        void add_record(Archive::Fields &p_fields, const ArchiveRecordInput &p_record)
        {
            const auto root = nlohmann::json::parse(p_record.m_document);
            const nlohmann::json manifest{
                {"version", 1}, {"buffer_count", p_record.m_arrays.size()}, {"root", root}};
            p_fields.emplace("torchfea/record", Archive::encode_bytes(manifest.dump()));
            for (size_t i = 0; i < p_record.m_arrays.size(); ++i)
            {
                const auto &array = p_record.m_arrays[i];
                if (!array.m_data && array.m_count)
                    throw std::invalid_argument("Null archive array buffer");
                const auto bytes =
                    array.m_count ? std::string_view(reinterpret_cast<const char *>(array.m_data), array.m_count)
                                : std::string_view{};
                p_fields.emplace("torchfea/buffer_" + std::to_string(i), Archive::encode_bytes(bytes));
            }
        }
    } // namespace

    Archive::Archive(const std::filesystem::path &p_path)
        : m_archive(zip_open(p_path.string().c_str(), ZIP_RDONLY, nullptr), zip_discard)
    {
        if (!this->m_archive)
            throw std::runtime_error("Cannot open " + p_path.string());
    }

    bool Archive::contains(const std::string &p_name) const
    {
        return zip_name_locate(this->m_archive.get(), (p_name + ".npy").c_str(), 0) >= 0;
    }

    std::string Archive::read_bytes(const std::string &p_name) const
    {
        return this->read_entry(p_name).m_bytes;
    }

    template <class Value> std::vector<Value> Archive::read_array(const std::string &p_name) const
    {
        return read_values<Value>(p_name, false);
    }

    template <class Value> Value Archive::read_scalar(const std::string &p_name) const
    {
        return read_values<Value>(p_name, true).front();
    }

    std::vector<std::string> Archive::read_record() const
    {
        if (!this->contains("torchfea/record"))
            return {};
        const auto manifest = nlohmann::json::parse(this->read_bytes("torchfea/record"));
        if (manifest.at("version") != 1)
            throw std::invalid_argument("Unsupported TorchFEA archive record version");
        const auto count = manifest.at("buffer_count").get<size_t>();
        if (count >= static_cast<size_t>(zip_get_num_entries(this->m_archive.get(), 0)))
            throw std::invalid_argument("Incomplete TorchFEA archive record");
        std::vector<std::string> fields{manifest.at("root").dump()};
        fields.reserve(count + 1);
        for (size_t i = 0; i < count; ++i)
            fields.push_back(this->read_bytes("torchfea/buffer_" + std::to_string(i)));
        return fields;
    }

    std::optional<std::string> Archive::read_source() const
    {
        if (!this->contains("source_code"))
            return {};
        auto [header, bytes] = this->read_entry("source_code");
        if (header.find("'descr': '|u1'") == std::string::npos)
            return {};
        return bytes;
    }

    std::string Archive::encode_bytes(std::string_view p_bytes)
    {
        return npy("|u1", std::to_string(p_bytes.size()) + ",", p_bytes);
    }

    template <class Value> std::string Archive::encode_array(std::span<const Value> p_values)
    {
        return encode_numeric(p_values, numeric_shape<Value>(p_values.size()));
    }

    template <class Value> std::string Archive::encode_scalar(Value p_value)
    {
        if constexpr (std::is_same_v<Value, bool>)
            return npy("|b1", "", std::string(1, p_value));
        else
            return encode_numeric(std::span<const Value>(&p_value, 1), "");
    }

    void Archive::write(const std::filesystem::path &p_path, Fields p_fields,
                        const std::optional<ArchiveRecordInput> &p_record)
    {
        if (p_record)
            add_record(p_fields, *p_record);
        std::unique_ptr<zip_t, decltype(&zip_discard)> archive(
            zip_open(p_path.string().c_str(), ZIP_CREATE | ZIP_TRUNCATE, nullptr), zip_discard);
        if (!archive)
        {
            throw std::runtime_error("Cannot create " + p_path.string());
        }
        for (const auto &[name, bytes] : p_fields)
        {
            std::unique_ptr<zip_source_t, decltype(&zip_source_free)> source(
                zip_source_buffer(archive.get(), bytes.data(), bytes.size(), 0), zip_source_free);
            if (!source || zip_file_add(archive.get(), (name + ".npy").c_str(), source.get(), 0) < 0)
            {
                throw std::runtime_error(zip_strerror(archive.get()));
            }
            source.release(); // libzip owns the successfully appended entry.
        }
        if (zip_close(archive.get()) < 0)
        {
            throw std::runtime_error(zip_strerror(archive.get()));
        }
        archive.release(); // zip_close released the archive.
    }

    Archive::Entry Archive::read_entry(const std::string &p_name) const
    {
        const auto filename = p_name + ".npy";
        zip_stat_t stat;
        if (zip_stat(this->m_archive.get(), filename.c_str(), 0, &stat) < 0)
        {
            throw std::runtime_error(std::string("Missing ") + filename);
        }
        std::unique_ptr<zip_file_t, decltype(&zip_fclose)> file(zip_fopen(this->m_archive.get(), filename.c_str(), 0),
                                                                zip_fclose);
        if (!file)
        {
            throw std::runtime_error(zip_strerror(this->m_archive.get()));
        }
        const auto read = [&](char *p_destination, size_t p_length)
        {
            while (p_length)
            {
                const auto got = zip_fread(file.get(), p_destination, p_length);
                if (got <= 0)
                    throw std::runtime_error("Truncated NPZ field: " + filename);
                p_destination += got;
                p_length -= static_cast<size_t>(got);
            }
        };
        std::array<char, 8> prefix;
        read(prefix.data(), prefix.size());
        if (std::string_view(prefix.data(), 6) != "\x93NUMPY" || prefix[6] < 1 || prefix[6] > 3 ||
            prefix[7] != 0)
            throw std::runtime_error("Invalid NPY header in " + filename);
        const size_t width = prefix[6] == 1 ? 2 : 4;
        std::array<uint8_t, 4> encoded{};
        read(reinterpret_cast<char *>(encoded.data()), width);
        uint32_t length = 0;
        for (size_t i = 0; i < width; ++i)
            length |= uint32_t(encoded[i]) << (8 * i);
        const uint64_t offset = prefix.size() + width + static_cast<uint64_t>(length);
        if (offset > stat.size || stat.size - offset > std::string{}.max_size())
            throw std::runtime_error("Invalid NPY field size: " + filename);
        std::string header(length, '\0');
        read(header.data(), header.size());
        std::string bytes(static_cast<size_t>(stat.size - offset), '\0');
        read(bytes.data(), bytes.size());
        return {std::move(header), std::move(bytes)};
    }

    template <class Value>
    std::vector<Value> Archive::read_values(const std::string &p_name, bool p_scalar) const
    {
        const auto [header, bytes] = this->read_entry(p_name);
        const size_t count = bytes.size() / sizeof(Value);
        const auto shape = p_scalar ? std::string{} : numeric_shape<Value>(count);
        if (bytes.size() % sizeof(Value) || (p_scalar && count != 1) ||
            header.find("'descr': '" + numeric_dtype<Value>() + "'") == std::string::npos ||
            header.find("'fortran_order': False") == std::string::npos ||
            header.find("'shape': (" + shape + ")") == std::string::npos)
        {
            throw std::runtime_error("Invalid native result array: " + p_name);
        }
        std::vector<Value> values(count);
        if (count)
        {
            std::memcpy(values.data(), bytes.data(), bytes.size());
        }
        return values;
    }


    template std::vector<double> Archive::read_array<double>(const std::string &) const;
    template std::vector<Point> Archive::read_array<Point>(const std::string &) const;
    template double Archive::read_scalar<double>(const std::string &) const;
    template int32_t Archive::read_scalar<int32_t>(const std::string &) const;
    template std::string Archive::encode_array<double>(std::span<const double>);
    template std::string Archive::encode_array<Point>(std::span<const Point>);
    template std::string Archive::encode_scalar<double>(double);
    template std::string Archive::encode_scalar<int32_t>(int32_t);
    template std::string Archive::encode_scalar<bool>(bool);
} // namespace torchfea
