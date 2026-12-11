#include "controller.h"

#include "model/assembler.h"

#include <utility>

namespace torchfea
{
    FEAController::FEAController(AssemblyDefinition p_definition,
                                 std::map<std::string, std::shared_ptr<Part>> p_parts,
                                 const StaticOptions p_options, const torch::Device p_device)
        : m_parts(std::move(p_parts)), m_assembly(std::make_unique<Assembly>(std::move(p_definition))),
          m_assembler(new Assembler(*this->m_assembly, this->m_parts, p_device)),
          m_solver(std::make_unique<StaticImplicitSolver>(p_options))
    {
        this->m_assembler->update();
    }

    FEAController::~FEAController() = default;

    Assembly &FEAController::get_assembly()
    {
        return *this->m_assembly;
    }

    const Assembly &FEAController::get_assembly() const
    {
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

    Assembler &FEAController::get_assembler()
    {
        return *this->m_assembler;
    }

    const Assembler &FEAController::get_assembler() const
    {
        return *this->m_assembler;
    }

    std::vector<StaticResult> FEAController::solve(const torch::Tensor &p_gc0)
    {
        return this->m_solver->solve(*this->m_assembler, p_gc0);
    }

    torch::Tensor FEAController::get_sensitivity(
        const std::string &p_name, const torch::Tensor &p_design,
        const std::function<torch::Tensor(const Assembler &, const torch::Tensor &)> &p_objective)
    {
        return this->m_solver->get_sensitivity(*this->m_assembler, p_name, p_design, p_objective);
    }
}  // namespace torchfea
