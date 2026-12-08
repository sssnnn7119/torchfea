#include "solver/static/result.h"

#include "detail/tensor_graph.h"
#include "detail/numpy_archive.h"
#include "detail/serialization.h"

namespace torchfea
{
    StaticResult::StaticResult(const torch::Tensor &p_GC, std::optional<WorkCondition> p_work_conditions,
                               const std::map<std::string, torch::Tensor> &p_jacobian,
                               const double p_total_time,
                               std::map<std::string, std::vector<double>> p_time_items,
                               const bool p_converged, std::optional<std::string> p_model_hash,
                               std::optional<std::string> p_compatibility_hash)
    {
        this->m_GC = p_GC.detach().clone();
        this->m_converged = p_converged;
        this->m_model_hash = std::move(p_model_hash);
        this->m_compatibility_hash = std::move(p_compatibility_hash);
        for (const auto &item : p_jacobian)
        {
            this->m_jacobian.emplace(item.first, item.second.detach().clone());
        }
        this->m_work_conditions = std::move(p_work_conditions);
        this->m_total_time = p_total_time;
        this->m_time_items = std::move(p_time_items);
    }
    StaticResult StaticResult::getstate() const
    {
        auto state = *this;
        state.m_K_solver.reset();
        state.m_K_sp = torch::Tensor{};
        return state;
    }
    void StaticResult::setstate(const StaticResult &p_state)
    {
        *this = p_state;
        this->remove_stored_factorization();
    }
    void StaticResult::factorize_stiffness_matrix(Assembly &p_assembly)
    {
        p_assembly.set_work_conditions(this->m_work_conditions.value());
        const auto [_, K_indices, K_values] = p_assembly.assemble_Stiffness_Matrix({}, this->m_GC);
        auto solver = std::shared_ptr<SparseSolver>(
            new SparseSolver(SparseSolver::from_coo(K_indices, K_values, this->m_GC.numel())));
        solver->factorize();
        this->m_K_solver = solver;
        this->m_K_sp = solver->m_matrix;
        this->m_if_factorized = true;
    }
    void StaticResult::remove_stored_factorization()
    {
        this->m_K_solver.reset();
        this->m_K_sp = torch::Tensor{};
        this->m_if_factorized = false;
    }
    void StaticResult::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        p_graph.detach(this->m_GC);
        p_graph.detach(this->m_jacobian);
        if (this->m_work_conditions)
        {
            p_graph.detach(*this->m_work_conditions);
        }
        p_graph.detach(this->m_K_sp);
    }
    void StaticResult::save(const std::filesystem::path &p_path) const
    {
        if (!this->m_model_hash || this->m_model_hash->empty())
        {
            throw std::invalid_argument("Cannot save a result without a model hash.");
        }
        const auto serialized_work_conditions = this->m_work_conditions.value()._serialize();
        auto time_items = detail::dictionary();
        for (const auto &[name, items] : this->m_time_items)
        {
            time_items.insert(name, items);
        }
        std::map<std::string, c10::IValue> archive{
            {"GC", this->m_GC.cpu()},           {"work_conditions", serialized_work_conditions},
            {"total_time", this->m_total_time}, {"time_items", time_items},
            {"converged", this->m_converged},   {"model_hash", *this->m_model_hash}};
        if (this->m_compatibility_hash && !this->m_compatibility_hash->empty())
        {
            archive["compatibility_hash"] = *this->m_compatibility_hash;
        }
        detail::savez_compressed(p_path, archive);
    }
    std::shared_ptr<StaticResult> StaticResult::load(const std::filesystem::path &p_path)
    {
        const auto data = detail::load_npz(p_path);
        const auto GC = data.at("GC").toTensor();
        const auto total_time = data.at("total_time").toTensor().item<double>();
        std::map<std::string, std::vector<double>> time_items;
        for (const auto &item : data.at("time_items").toGenericDict())
        {
            auto &values = time_items[item.key().toStringRef()];
            for (const auto &value : item.value().toListRef())
            {
                values.push_back(value.toScalar().toDouble());
            }
        }
        const auto converged = data.at("converged").toTensor().flatten()[0].item<bool>();
        const auto model_hash = data.at("model_hash").toStringRef();
        const auto compatibility_hash = data.contains("compatibility_hash")
                                            ? std::optional(data.at("compatibility_hash").toStringRef())
                                            : std::nullopt;
        const auto &serialized_work_conditions = data.at("work_conditions");
        std::optional<WorkCondition> work_conditions;
        if (!serialized_work_conditions.isNone())
        {
            const auto obj = std::dynamic_pointer_cast<WorkCondition>(
                Serializable::_deserialize(serialized_work_conditions));
            if (!obj)
            {
                throw std::invalid_argument("Invalid result work condition.");
            }
            work_conditions = *obj;
        }
        return std::make_shared<StaticResult>(
            GC, std::move(work_conditions), std::map<std::string, torch::Tensor>{}, total_time,
            std::move(time_items), converged, model_hash, compatibility_hash);
    }
} // namespace torchfea
