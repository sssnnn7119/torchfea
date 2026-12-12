#include "controller.h"

#include "assembly/assembly.h"

#include <utility>

namespace torchfea
{
    FEAController::FEAController(AssemblyDefinition p_definition,
                                 const StaticOptions p_options)
        : m_assembly_def(std::move(p_definition)),
          m_solver(std::make_unique<StaticImplicitSolver>(p_options))
    {
    }

    FEAController::~FEAController() = default;

    Part &FEAController::get_part(const std::string &p_name)
    {
        return this->get_assembly().get_part(p_name);
    }

    const Part &FEAController::get_part(const std::string &p_name) const
    {
        return this->get_assembly().get_part(p_name);
    }

    Assembly &FEAController::get_assembly()
    {
        TORCH_CHECK(this->m_assembly, "Build the assembly or solve before accessing the model.");
        return *this->m_assembly;
    }

    const Assembly &FEAController::get_assembly() const
    {
        TORCH_CHECK(this->m_assembly, "Build the assembly or solve before accessing the model.");
        return *this->m_assembly;
    }

    StaticImplicitSolver &FEAController::get_solver()
    {
        return *this->m_solver;
    }

    const StaticImplicitSolver &FEAController::get_solver() const
    {
        return *this->m_solver;
    }

    void FEAController::set_solver(std::unique_ptr<StaticImplicitSolver> p_solver)
    {
        TORCH_CHECK(p_solver, "Provide a static solver for this controller.");
        this->m_solver = std::move(p_solver);
    }

    Assembly &FEAController::build_assembly()
    {
        auto assembly = this->m_assembly_def.create_component();
        assembly->bind_parents();
        this->m_assembly = std::move(assembly);
        return *this->m_assembly;
    }

    std::vector<StaticResult> FEAController::initialize(const torch::Tensor &p_gc0)
    {
        // The caller may pass a tensor member of the previous assembly.
        const auto gc0 = p_gc0;
        auto &assembly = this->build_assembly();
        const torch::NoGradGuard numeric_phase;
        assembly.build_runtimes(this->m_solver->get_worker_devices());
        return this->m_solver->solve_prepared(assembly, gc0);
    }

    std::vector<StaticResult> FEAController::solve(const torch::Tensor &p_gc0)
    {
        return this->initialize(p_gc0);
    }

    torch::Tensor FEAController::get_sensitivity(
        const std::string &p_name, const torch::Tensor &p_design,
        const std::function<void(const torch::Tensor &)> &p_apply_design,
            const std::function<torch::Tensor(const AssemblyRuntime &, const torch::Tensor &)> &p_objective)
    {
        return this->m_solver->get_sensitivity(this->get_assembly(), p_name, p_design, p_apply_design,
                                               p_objective);
    }
}  // namespace torchfea
