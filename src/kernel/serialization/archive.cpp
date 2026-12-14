#include "serialization/archive.h"

#include "assembly/work_condition.h"
#include "serialization/definition.h"

#include <zip.h>

#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <memory>

namespace torchfea::archive
{
    static_assert(std::endian::native == std::endian::little);

    void Writer::integer(const int64_t p_value)
    {
        this->m_data.append(reinterpret_cast<const char *>(&p_value), sizeof(p_value));
    }

    void Writer::real(const double p_value)
    {
        this->integer(std::bit_cast<int64_t>(p_value));
    }

    void Writer::text(const std::string_view p_value)
    {
        this->integer(p_value.size());
        this->m_data.append(p_value);
    }

    void Writer::indices(const std::vector<int64_t> &p_values)
    {
        this->integer(p_values.size());
        if (!p_values.empty())
        {
            this->m_data.append(reinterpret_cast<const char *>(p_values.data()), p_values.size() * sizeof(int64_t));
        }
    }

    void Writer::tensor(const torch::Tensor &p_value)
    {
        if (!p_value.defined())
        {
            this->text("None");
            return;
        }
        TORCH_CHECK(p_value.layout() == torch::kStrided && p_value.is_floating_point(),
                    "Expected a dense floating tensor.");
        const auto value = p_value.detach().cpu().resolve_neg().contiguous();
        this->text(c10::getDtypeNames(value.scalar_type()).first);
        this->indices(value.sizes().vec());
        if (value.numel())
        {
            this->m_data.append(static_cast<const char *>(value.const_data_ptr()), value.nbytes());
        }
    }

    void LoadParameterType::check(const torch::Tensor &p_values) const
    {
        TORCH_CHECK(p_values.defined() && p_values.scalar_type() == torch::kDouble && p_values.dim() == 1 &&
                        (p_values.numel() == this->m_count ||
                         (this->m_optional_length && p_values.numel() == this->m_count + 1)),
                    "Invalid flat load parameter vector.");
    }

    void Writer::condition(const WorkCondition &p_step)
    {
        this->text(p_step.m_name);
        const auto &types = registry();
        this->named(p_step.m_load_parameters,
                    [&](const auto &p_parameters)
                    {
                        TORCH_CHECK(p_parameters, "Missing load parameters in work condition: ", p_step.m_name);
                        const auto &tag = types.m_parameter_tags.at(typeid(*p_parameters));
                        types.m_parameter_types.at(tag).check(p_parameters->m_values);
                        this->text(tag);
                        this->tensor(p_parameters->m_values);
                    });
    }

    int64_t Reader::integer()
    {
        int64_t value;
        std::memcpy(&value, this->_take(sizeof(value)).data(), sizeof(value));
        return value;
    }

    double Reader::real()
    {
        return std::bit_cast<double>(this->integer());
    }

    size_t Reader::count()
    {
        const auto size = this->integer();
        TORCH_CHECK(size >= 0 && static_cast<uint64_t>(size) <= this->m_data.size(), "Invalid archive length.");
        return static_cast<size_t>(size);
    }

    std::string Reader::text()
    {
        return std::string(this->_take(this->count()));
    }

    std::vector<int64_t> Reader::indices()
    {
        const auto size = this->count();
        TORCH_CHECK(size <= this->m_data.size() / sizeof(int64_t), "Truncated index array.");
        std::vector<int64_t> values(size);
        if (size)
        {
            std::memcpy(values.data(), this->_take(size * sizeof(int64_t)).data(), size * sizeof(int64_t));
        }
        return values;
    }

    torch::Tensor Reader::tensor()
    {
        const auto tag = this->text();
        if (tag == "None")
        {
            return {};
        }
        const auto dtype = c10::getStringToDtypeMap().at(tag);
        TORCH_CHECK(at::isFloatingType(dtype), "Invalid tensor type: ", tag);
        const auto shape = this->indices();
        TORCH_CHECK(shape.size() <= 64, "Invalid tensor rank.");
        size_t bytes = c10::elementSize(dtype);
        for (const auto length : shape)
        {
            TORCH_CHECK(length >= 0 && (!length || bytes <= std::numeric_limits<size_t>::max() / length),
                        "Invalid tensor dimensions.");
            bytes *= length;
        }
        const auto data = this->_take(bytes);
        auto value = torch::empty(shape, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
        if (bytes)
        {
            std::memcpy(value.mutable_data_ptr(), data.data(), bytes);
        }
        return value;
    }

    WorkCondition Reader::condition()
    {
        WorkCondition step{this->text(), {}};
        const auto &types = registry().m_parameter_types;
        this->named(step.m_load_parameters,
                    [&]
                    {
                        const auto tag = this->text();
                        const auto it = types.find(tag);
                        TORCH_CHECK(it != types.end(), "Unknown load parameter type: ", tag);
                        auto values = this->tensor();
                        it->second.check(values);
                        auto parameters = it->second.m_create();
                        parameters->m_values = std::move(values);
                        return parameters;
                    });
        return step;
    }

    void Reader::finish() const
    {
        TORCH_CHECK(this->m_data.empty(), "Unexpected trailing archive data.");
    }

    std::string_view Reader::_take(const size_t p_bytes)
    {
        TORCH_CHECK(p_bytes <= this->m_data.size(), "Truncated archive member.");
        const auto bytes = this->m_data.substr(0, p_bytes);
        this->m_data.remove_prefix(p_bytes);
        return bytes;
    }

    void save(const std::filesystem::path &p_path, const std::map<std::string, std::string_view> &p_members)
    {
        const auto path = p_path.u8string();
        std::unique_ptr<zip_t, decltype(&zip_discard)> file(
            zip_open(reinterpret_cast<const char *>(path.c_str()), ZIP_CREATE | ZIP_TRUNCATE, nullptr), zip_discard);
        TORCH_CHECK(file, "Cannot create archive: ", p_path);
        for (const auto &[name, data] : p_members)
        {
            auto *source = zip_source_buffer(file.get(), data.data(), data.size(), 0);
            TORCH_CHECK(source, zip_strerror(file.get()));
            if (zip_file_add(file.get(), name.c_str(), source, 0) < 0)
            {
                zip_source_free(source);
                TORCH_CHECK(false, zip_strerror(file.get()));
            }
        }
        TORCH_CHECK(zip_close(file.get()) == 0, "Cannot write archive: ", p_path);
        file.release();
    }

    std::map<std::string, std::string> load(const std::filesystem::path &p_path, const std::string_view p_format,
                                            const std::vector<std::string> &p_names)
    {
        const auto path = p_path.u8string();
        std::unique_ptr<zip_t, decltype(&zip_discard)> file(
            zip_open(reinterpret_cast<const char *>(path.c_str()), ZIP_RDONLY | ZIP_CHECKCONS, nullptr), zip_discard);
        TORCH_CHECK(file, "Cannot open archive: ", p_path);
        /// @param[in] p_name Required ZIP member.
        /// @return Uncompressed bytes of that member.
        const auto read = [&](const std::string &p_name)
        {
            std::unique_ptr<zip_file_t, decltype(&zip_fclose)> member(zip_fopen(file.get(), p_name.c_str(), 0),
                                                                      zip_fclose);
            TORCH_CHECK(member, "Missing archive member: ", p_name);
            std::string data;
            std::array<char, 65536> buffer;
            while (const auto bytes = zip_fread(member.get(), buffer.data(), buffer.size()))
            {
                TORCH_CHECK(bytes > 0, "Corrupt archive member: ", p_name);
                data.append(buffer.data(), static_cast<size_t>(bytes));
            }
            return data;
        };
        TORCH_CHECK(read("format") == p_format, "Wrong archive kind or unsupported version: ", p_path);
        std::map<std::string, std::string> result;
        for (const auto &name : p_names)
        {
            result.emplace(name, read(name));
        }
        return result;
    }
} // namespace torchfea::archive
