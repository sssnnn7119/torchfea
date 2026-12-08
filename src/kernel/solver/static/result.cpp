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
                for (const auto &[name, enabled] : p_flags)
                    entries.push_back({name, enabled});
                return entries;
            };
            auto load_info = Json::array();
            for (const auto &[name, value] : p_conditions.m_load_info)
            {
                const auto tensor = value.cpu().contiguous();
                const std::span data(tensor.const_data_ptr<double>(), tensor.numel());
                load_info.push_back({name, tensor.sizes().vec(), std::vector<double>(data.begin(), data.end())});
            }
            return Json{{"load_info", std::move(load_info)},
                        {"ins_enabled", encode_flags(p_conditions.m_ins_enabled)},
                        {"load_enabled", encode_flags(p_conditions.m_load_enabled)},
                        {"constraint_enabled", encode_flags(p_conditions.m_constraint_enabled)},
                        {"boundary_enabled", encode_flags(p_conditions.m_boundary_enabled)}}.dump();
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
                    flags.emplace(item.at(0).get<std::string>(), item.at(1).get<bool>());
                return flags;
            };
            WorkCondition result;
            result.m_ins_enabled = decode_flags(document.at("ins_enabled"));
            result.m_load_enabled = decode_flags(document.at("load_enabled"));
            result.m_constraint_enabled = decode_flags(document.at("constraint_enabled"));
            result.m_boundary_enabled = decode_flags(document.at("boundary_enabled"));
            for (const auto &item : document.at("load_info"))
            {
                const auto shape = item.at(1).get<std::vector<int64_t>>();
                const auto data = item.at(2).get<std::vector<double>>();
                result.m_load_info.emplace_back(item.at(0).get<std::string>(), at::tensor(data, at::kDouble).reshape(shape));
            }
            return result;
        }
    } // namespace

    void StaticResult::factorize_stiffness_matrix(Assembly &p_assembly)
    {
        p_assembly.set_work_conditions(this->m_work_conditions);
        p_assembly.initialize_placed_mesh();
        const auto [R, K_indices, K_values] = p_assembly.assemble_Stiffness_Matrix(this->m_GC);
        const auto matrix = at::sparse_coo_tensor(K_indices, K_values, {this->m_GC.numel(), this->m_GC.numel()},
                                                  K_values.options().layout(at::kSparse));
        auto solver = std::make_shared<SparseSolver>();
        solver->factorize(matrix);
        this->m_K_solver = std::move(solver);
        this->m_K_sp = matrix.coalesce().to_sparse_csr();
        this->m_if_factorized = true;
    }

    void StaticResult::remove_stored_factorization()
    {
        this->m_K_solver.reset();
        this->m_K_sp.reset();
        this->m_if_factorized = false;
    }

    StaticResult StaticResult::load(const std::filesystem::path &p_path)
    {
        const Archive archive(p_path);
        StaticResult result{};
        result.m_GC = at::tensor(archive.read_array<double>("GC"), at::kDouble);
        result.m_displacement = archive.read_array<Point>("displacement");
        result.m_work_conditions = decode_work_conditions(archive.read_bytes("work_conditions"));
        result.m_energy = archive.read_scalar<double>("energy");
        result.m_residual = archive.read_scalar<double>("residual");
        result.m_total_time = archive.read_scalar<double>("total_time");
        const auto converged = archive.read_bytes("converged");
        if (result.m_displacement.empty() || !result.m_GC.numel() ||
            (converged != std::string(1, 1) && converged != std::string(1, 0)))
            throw std::runtime_error("Invalid native static result");
        result.m_converged = converged[0] != 0;
        if (archive.contains("load_factor"))
            result.m_load_factor = archive.read_scalar<double>("load_factor");
        for (size_t i = 0; i < result.m_time_items.size(); ++i)
        {
            const auto name = "timing_" + std::to_string(i);
            if (archive.contains(name))
                result.m_time_items[std::array{"assemble", "linear", "line_search", "step"}[i]] = archive.read_array<double>(name);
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
        const auto GC = this->m_GC.to(at::kCPU).contiguous();
        Archive::Fields fields{
            {"GC", Archive::encode_array(std::span(GC.const_data_ptr<double>(), static_cast<size_t>(GC.numel())))},
            {"displacement", Archive::encode_array(std::span(this->m_displacement))},
            {"iterations", Archive::encode_scalar(static_cast<int32_t>(this->m_iterations))},
            {"energy", Archive::encode_scalar(this->m_energy)},
            {"residual", Archive::encode_scalar(this->m_residual)},
            {"work_conditions", Archive::encode_bytes(encode_work_conditions(this->m_work_conditions))},
            {"total_time", Archive::encode_scalar(this->m_total_time)},
            {"load_factor", Archive::encode_scalar(this->m_load_factor)},
            {"converged", Archive::encode_scalar(this->m_converged)}};
        for (size_t index = 0; index < this->m_time_items.size(); ++index)
            fields["timing_" + std::to_string(index)] = Archive::encode_array(std::span(this->m_time_items.at(std::array{"assemble", "linear", "line_search", "step"}[index])));
        Archive::write(p_path, std::move(fields), p_record);
    }
} // namespace torchfea
