#include "solver/static/result.h"

#include "../../serialization/archive.h"

namespace torchfea
{
    namespace
    {
        constexpr std::string_view format = "TorchFEA.StaticResult.1";
    }

    void StaticResult::save(const std::filesystem::path &p_path) const
    {
        archive::Writer condition, gc, status;
        condition.condition(this->m_work_condition);
        gc.tensor(this->m_gc);
        status.integer(this->m_converged);
        status.real(this->m_factor);
        status.text(this->m_backend);
        status.text(this->m_execution_device.str());
        archive::save(p_path, {{"format", format}, {"work_condition", condition.m_data},
                               {"gc", gc.m_data}, {"status", status.m_data}});
    }

    StaticResult StaticResult::load(const std::filesystem::path &p_path)
    {
        const auto data = archive::load(p_path, format, {"work_condition", "gc", "status"});
        archive::Reader condition(data.at("work_condition"));
        archive::Reader gc(data.at("gc"));
        archive::Reader status(data.at("status"));
        StaticResult result;
        result.m_work_condition = condition.condition();
        result.m_gc = gc.tensor();
        const auto converged = status.integer();
        result.m_converged = converged == 1;
        result.m_factor = status.real();
        result.m_backend = status.text();
        result.m_execution_device = torch::Device(status.text());
        condition.finish();
        gc.finish();
        status.finish();
        TORCH_CHECK((converged == 0 || converged == 1) && result.m_factor >= 0. && result.m_factor <= 1. &&
                        (!result.m_converged || (result.m_gc.defined() && result.m_factor >= 1. - 1e-14)),
                    "Invalid static result status.");
        TORCH_CHECK(!result.m_gc.defined() || (result.m_gc.dim() == 1 && result.m_gc.scalar_type() == torch::kDouble),
                    "Expected a float64 displacement vector.");
        return result;
    }
}  // namespace torchfea
