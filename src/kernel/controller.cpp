#include "controller.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"

#include <unordered_map>
#include <utility>

namespace torchfea
{
    namespace
    {
        constexpr std::string_view model_format = "TorchFEA.Model.7";
    }

    FEAController::FEAController(AssemblyDefinition p_definition, StaticOptions p_options)
        : m_assembly_def(std::move(p_definition)),
          m_solver(std::make_unique<StaticImplicitSolver>(std::move(p_options)))
    {
    }

    Assembly &FEAController::get_assembly()
    {
        TORCH_CHECK(this->m_assembly, "Initialize the assembly or solve before accessing the model.");
        return *this->m_assembly;
    }

    const Assembly &FEAController::get_assembly() const
    {
        TORCH_CHECK(this->m_assembly, "Initialize the assembly or solve before accessing the model.");
        return *this->m_assembly;
    }

    void FEAController::set_solver(std::unique_ptr<StaticImplicitSolver> p_solver)
    {
        TORCH_CHECK(p_solver, "Provide a static solver for this controller.");
        this->m_solver = std::move(p_solver);
        this->m_solver->m_results.clear();
    }

    bool FEAController::_has_complete_loads() const
    {
        const auto &loads = this->m_assembly_def.get_loads();
        for (const auto &step : this->m_solver->m_steps)
        {
            const auto &parameters = step.m_condition.m_load_parameters;
            if (parameters.size() != loads.size())
            {
                return false;
            }
            for (const auto &[name, load] : loads)
            {
                const auto target = parameters.find(name);
                if (target == parameters.end() || !target->second || target->second->get_type() != load->get_type())
                {
                    return false;
                }
            }
        }
        return true;
    }

    void FEAController::save_model(const std::filesystem::path &p_path) const
    {
        TORCH_CHECK(this->_has_complete_loads(), "Provide matching parameters for every load in each work condition.");
        archive::Writer definition;
        this->m_assembly_def.serialize(definition);
        archive::Writer solver;
        this->m_solver->serialize(solver);
        archive::save(p_path, {{"format", model_format},
                               {"model_hash", AssemblyDefinition::model_hash(definition.m_data)},
                               {"definition", definition.m_data},
                               {"solver", solver.m_data}});
    }

    std::shared_ptr<FEAController> FEAController::load_model(const std::filesystem::path &p_path,
                                                             std::vector<torch::Device> p_devices)
    {
        const auto data = archive::load(p_path, model_format, {"model_hash", "definition", "solver"});
        archive::Reader model(data.at("definition"));
        auto definition = AssemblyDefinition::deserialize(model);
        if (!definition)
        {
            return {};
        }
        model.finish();
        TORCH_CHECK(data.at("model_hash") == AssemblyDefinition::model_hash(data.at("definition")),
                    "Stored model hash does not match the assembly definition.");

        archive::Reader tasks(data.at("solver"));
        auto solver = StaticImplicitSolver::deserialize(tasks, std::move(p_devices));
        if (!solver)
        {
            return {};
        }
        tasks.finish();

        auto controller = std::make_shared<FEAController>(std::move(*definition));
        controller->set_solver(std::move(solver));
        return controller->_has_complete_loads() ? controller : nullptr;
    }

    Assembly &FEAController::initialize()
    {
        const torch::NoGradGuard numeric_phase;
        auto assembly = this->m_assembly_def.create_component();
        assembly->initialize();
        this->m_assembly = std::move(assembly);
        this->m_solver->m_results.clear();
        return *this->m_assembly;
    }

    std::vector<StaticResult> FEAController::solve(const InitialGC &p_gc0)
    {
        // Reuse the working model, including all parameter edits since initialization.
        auto &assembly = this->m_assembly ? *this->m_assembly : this->initialize();
        auto &solver = *this->m_solver;
        solver.m_results.clear();
        TORCH_CHECK(!solver.m_steps.empty(), "Define a root work condition first.");

        // Validate only the supplied root guesses before preparing device caches.
        const torch::NoGradGuard numeric_phase;
        const auto size = static_cast<int64_t>(assembly.get_num_gc_dofs());
        for (const auto &[name, gc] : p_gc0)
        {
            const auto step = solver.m_indices.find(name);
            TORCH_CHECK(step != solver.m_indices.end(), "Unknown work condition for initial GC: ", name);
            TORCH_CHECK(!solver.m_steps[step->second].m_parent,
                        "Initial GC is only allowed for root work conditions: ", name);
            TORCH_CHECK(gc.defined() && gc.layout() == torch::kStrided && gc.dim() == 1 &&
                            gc.scalar_type() == torch::kDouble && gc.numel() == size &&
                            torch::isfinite(gc).all().item<bool>(),
                        "Invalid initial GC for ", name, ": expected a finite float64 vector of length ", size);
        }

        // Prepare reference geometry once. All device copies are local to this solve.
        const auto cpu = assembly.shallow_copy(torch::kCPU, false);
        cpu->prepare();
        std::unordered_map<torch::Device, std::shared_ptr<Assembly>> models{{torch::kCPU, cpu}};
        for (const auto requested : solver.get_options().m_worker_devices)
        {
            const auto device = resolve_device(requested);
            if (!models.contains(device))
            {
                models.emplace(device, cpu->shallow_copy(device));
            }
        }
        return solver.solve(models, p_gc0);
    }
} // namespace torchfea
