#include "solver/base_solver.h"

#include "detail/tensor_graph.h"

#include <ranges>

namespace torchfea
{
    void BaseSolver::initialize(std::shared_ptr<Assembly> p_assembly)
    {
        TORCH_CHECK(p_assembly, "Solver requires an initialized assembly.");
        this->m_assembly = std::move(p_assembly);
        this->m_RGC.clear();
        for (const auto &size : this->m_assembly->m_RGC_size)
        {
            this->m_RGC.push_back(torch::randn(size, this->m_assembly->m_device) * 0);
        }
        for (const auto &rp : this->m_assembly->m_reference_points | std::views::values)
        {
            this->m_RGC.at(rp->m_RGC_index)[-1] = 1e-5;
        }
        this->m_GC = this->m_assembly->_RGC2GC(this->m_RGC);
    }
    void BaseSolver::detach_tensor_attributes(detail::TensorGraph &p_graph)
    {
        p_graph.detach(this->m_assembly);
        p_graph.detach(this->m_RGC);
        p_graph.detach(this->m_GC);
    }
} // namespace torchfea
