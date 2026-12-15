#include "solver/static/result.h"

#include "serialization/archive.h"

namespace torchfea
{
    namespace
    {
        constexpr std::string_view format = "TorchFEA.StaticResult.3";
    }

    void StaticResult::save(const std::filesystem::path &p_path) const
    {
        archive::Writer condition;
        this->m_work_condition.serialize(condition);
        if (!this->m_converged && this->m_gc.defined())
        {
            TORCH_CHECK(this->m_accepted_condition.m_name == this->m_work_condition.m_name,
                        "A stopped step requires its accepted work condition.");
            this->m_accepted_condition.serialize(condition);
        }
        archive::Writer gc;
        gc.tensor(this->m_gc);
        archive::Writer status;
        status.integer(this->m_converged);
        status.real(this->m_factor);
        status.text(this->m_backend);
        status.text(this->m_execution_device.str());
        archive::save(p_path, {{"format", format},
                               {"model_hash", this->m_model_hash},
                               {"work_condition", condition.m_data},
                               {"gc", gc.m_data},
                               {"status", status.m_data}});
    }

    StaticResult StaticResult::load(const std::filesystem::path &p_path)
    {
        const auto data = archive::load(p_path, format, {"model_hash", "work_condition", "gc", "status"});
        archive::Reader condition(data.at("work_condition"));
        archive::Reader gc(data.at("gc"));
        archive::Reader status(data.at("status"));
        StaticResult result;
        result.m_model_hash = data.at("model_hash");
        result.m_work_condition = WorkCondition::deserialize(condition);
        if (result.m_work_condition.m_name.empty())
        {
            return {};
        }
        result.m_gc = gc.tensor();
        const auto converged = status.integer();
        result.m_converged = converged == 1;
        result.m_factor = status.real();
        result.m_backend = status.text();
        result.m_execution_device = torch::Device(status.text());
        if (!result.m_converged && result.m_gc.defined())
        {
            result.m_accepted_condition = WorkCondition::deserialize(condition);
            if (result.m_accepted_condition.m_name != result.m_work_condition.m_name)
            {
                return {};
            }
        }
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
} // namespace torchfea
