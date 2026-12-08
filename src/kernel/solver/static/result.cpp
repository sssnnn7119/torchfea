#include "solver/static/result.h"

#include "detail/tensor_graph.h"

namespace torchfea
{
    StaticResult::StaticResult(const torch::Tensor &p_GC, WorkCondition p_work_conditions,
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
    void StaticResult::factorize_stiffness_matrix(Assembly &p_assembly)
    {
        p_assembly.set_work_conditions(this->m_work_conditions);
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
        p_graph.detach(this->m_work_conditions);
        p_graph.detach(this->m_K_sp);
    }
} // namespace torchfea
