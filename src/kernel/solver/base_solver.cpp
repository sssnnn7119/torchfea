#include "solver/base_solver.h"

namespace torchfea
{
    void BaseSolver::initialize(std::shared_ptr<Assembly> p_assembly)
    {
        this->m_assembly = std::move(p_assembly);
    }
} // namespace torchfea
