#include "controller.h"
#include "converters/inp.h"
#include "io/archive.h"
namespace torchfea
{
    FEAController FEAController::from_inp(FeaInp p_input)
    {
        auto part = std::make_shared<Part>(part_from_inp(p_input));
        FEAController controller;
        controller.m_input = std::move(p_input);
        controller.m_assembly.m_instance = {part->m_name, std::move(part)};
        return controller;
    }
    StaticResult FEAController::solve(std::optional<std::reference_wrapper<std::ostream>> p_log,
                                      bool p_keep_adjoint) const
    {
        return m_solver.solve(m_assembly, p_log, p_keep_adjoint);
    }
    void FEAController::save_model(const std::filesystem::path &p_path, bool p_include_source) const
    {
        save_model_archive(*this, p_path, p_include_source);
    }
    FEAController FEAController::load_model(const std::filesystem::path &p_path)
    {
        return load_model_archive(p_path);
    }
} // namespace torchfea
