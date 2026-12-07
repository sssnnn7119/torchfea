#include "solver/static/result.h"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include "utils/tensor.h"

namespace torchfea
{
    namespace
    {
        using Json = nlohmann::json;

        /// Encodes named work conditions in registration order.
        /// @param[in] p_conditions Activation flags and load parameter tensors to save.
        /// @return JSON representation keyed by the original WorkCondition field names.
        std::string encode_work_conditions(const WorkCondition &p_conditions)
        {
            const auto encode_flags = [](const WorkCondition::Flags &p_flags) {
                auto entries = Json::array();
                for (const auto &item : p_flags)
                    entries.push_back({item.key(), item.value().has_value() ? Json(*item.value()) : Json(nullptr)});
                return entries;
            };
            auto load_info = Json::array();
            for (const auto &item : p_conditions.load_info)
            {
                const auto tensor = item.value().cpu().contiguous();
                const std::span data(tensor.const_data_ptr<double>(), tensor.numel());
                load_info.push_back({item.key(), tensor.sizes().vec(), std::vector<double>(data.begin(), data.end())});
            }
            return Json{{"load_info", std::move(load_info)},
                        {"ins_enabled", encode_flags(p_conditions.ins_enabled)},
                        {"load_enabled", encode_flags(p_conditions.load_enabled)},
                        {"constraint_enabled", encode_flags(p_conditions.constraint_enabled)},
                        {"boundary_enabled", encode_flags(p_conditions.boundary_enabled)}}.dump();
        }

        /// Reconstructs work conditions with their named tensors and flags.
        /// @param[in] p_document JSON representation read from a result archive.
        /// @return Independently owned named conditions.
        WorkCondition decode_work_conditions(const std::string &p_document)
        {
            const auto document = Json::parse(p_document);
            const auto decode_flags = [](const Json &p_entries) {
                WorkCondition::Flags flags;
                for (const auto &item : p_entries)
                {
                    const auto &value = item.at(1);
                    flags.insert(item.at(0).get<std::string>(),
                                 value.is_null() ? std::optional<bool>{} : std::optional{value.get<bool>()});
                }
                return flags;
            };
            WorkCondition result;
            result.ins_enabled = decode_flags(document.at("ins_enabled"));
            result.load_enabled = decode_flags(document.at("load_enabled"));
            result.constraint_enabled = decode_flags(document.at("constraint_enabled"));
            result.boundary_enabled = decode_flags(document.at("boundary_enabled"));
            for (const auto &item : document.at("load_info"))
            {
                const auto shape = item.at(1).get<std::vector<int64_t>>();
                const auto data = item.at(2).get<std::vector<double>>();
                result.load_info.insert(item.at(0).get<std::string>(), at::tensor(data, at::kDouble).reshape(shape));
            }
            return result;
        }
    } // namespace

    StaticResult StaticResult::load(const std::filesystem::path &p_path)
    {
        const Archive archive(p_path);
        StaticResult result{};
        result.GC = archive.read_array<double>("GC");
        result.m_displacement = archive.read_array<Point>("displacement");
        result.work_conditions = decode_work_conditions(archive.read_bytes("work_conditions"));
        result.m_energy = archive.read_scalar<double>("energy");
        result.m_residual = archive.read_scalar<double>("residual");
        result.total_time = archive.read_scalar<double>("total_time");
        const auto converged = archive.read_bytes("converged");
        if (result.m_displacement.empty() || result.GC.empty() ||
            (converged != std::string(1, 1) && converged != std::string(1, 0)))
            throw std::runtime_error("Invalid native static result");
        result.converged = converged[0] != 0;
        if (archive.contains("load_factor"))
            result.m_load_factor = archive.read_scalar<double>("load_factor");
        for (size_t i = 0; i < result.time_items.size(); ++i)
        {
            const auto name = "timing_" + std::to_string(i);
            if (archive.contains(name))
                result.time_items[i] = archive.read_array<double>(name);
        }
        result.m_iterations = -1; // Earlier archives omitted the iteration count.
        if (archive.contains("iterations"))
        {
            result.m_iterations = archive.read_scalar<int32_t>("iterations");
        }
        return result;
    }

    void StaticResult::save(const std::filesystem::path &p_path,
                            const std::optional<ArchiveRecordInput> &p_record) const
    {
        Archive::Fields fields{
            {"GC", Archive::encode_array(std::span(GC))},
            {"displacement", Archive::encode_array(std::span(m_displacement))},
            {"iterations", Archive::encode_scalar(static_cast<int32_t>(m_iterations))},
            {"energy", Archive::encode_scalar(m_energy)},
            {"residual", Archive::encode_scalar(m_residual)},
            {"work_conditions", Archive::encode_bytes(encode_work_conditions(work_conditions))},
            {"total_time", Archive::encode_scalar(total_time)},
            {"load_factor", Archive::encode_scalar(m_load_factor)},
            {"converged", Archive::encode_scalar(converged)}};
        for (size_t index = 0; index < time_items.size(); ++index)
            fields["timing_" + std::to_string(index)] = Archive::encode_array(std::span(time_items[index]));
        Archive::write(p_path, std::move(fields), p_record);
    }
} // namespace torchfea
