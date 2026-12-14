#include "controller.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"
#include "serialization/definition.h"

#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>

namespace torchfea
{
    namespace
    {
        constexpr std::string_view model_format = "TorchFEA.Model.4";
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

    void FEAController::save_model(const std::filesystem::path &p_path) const
    {
        const auto definition = archive::write_definition(this->m_assembly_def);
        const auto &solver = *this->m_solver;
        const auto &options = solver.get_options();
        archive::Writer settings;
        settings.integer(options.m_maximum_iteration);
        settings.real(options.m_tolerance);
        settings.real(options.m_initial_increment);
        settings.real(options.m_maximum_increment);
        settings.real(options.m_minimum_increment);
        settings.real(options.m_cutback_factor);
        settings.real(options.m_growth_factor);
        settings.integer(options.m_maximum_cutbacks);
        settings.real(options.m_maximum_step_length);
        settings.integer(options.m_worker_devices.size());
        for (const auto device : options.m_worker_devices)
        {
            settings.text(device.str());
        }

        archive::Writer steps;
        steps.integer(solver.m_steps.size());
        for (const auto &[condition, parent] : solver.m_steps)
        {
            steps.condition(condition);
            steps.text(parent ? solver.get_step_name(*parent) : std::string_view{});
        }
        archive::save(p_path, {{"format", model_format},
                               {"definition", definition},
                               {"solver", settings.m_data},
                               {"work_conditions", steps.m_data}});
    }

    std::shared_ptr<FEAController> FEAController::load_model(const std::filesystem::path &p_path,
                                                             std::vector<torch::Device> p_devices)
    {
        const auto data = archive::load(p_path, model_format, {"definition", "solver", "work_conditions"});
        archive::Reader settings(data.at("solver"));
        const auto read_limit = [&]
        {
            const auto value = settings.integer();
            TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), "Invalid static solver limit.");
            return static_cast<int>(value);
        };
        StaticOptions options;
        options.m_maximum_iteration = read_limit();
        options.m_tolerance = settings.real();
        options.m_initial_increment = settings.real();
        options.m_maximum_increment = settings.real();
        options.m_minimum_increment = settings.real();
        options.m_cutback_factor = settings.real();
        options.m_growth_factor = settings.real();
        options.m_maximum_cutbacks = read_limit();
        options.m_maximum_step_length = settings.real();
        for (auto n = settings.count(); n; --n)
        {
            options.m_worker_devices.emplace_back(settings.text());
        }
        settings.finish();
        if (!p_devices.empty())
        {
            options.m_worker_devices = std::move(p_devices);
        }

        auto controller =
            std::make_shared<FEAController>(archive::read_definition(data.at("definition")), std::move(options));
        archive::Reader steps(data.at("work_conditions"));
        const auto count = steps.count();
        for (size_t i = 0; i < count; ++i)
        {
            auto step = steps.condition();
            const auto parent = steps.text();
            controller->get_solver().add_step(std::move(step), parent.empty() ? std::nullopt : std::optional(parent));
        }
        steps.finish();
        return controller;
    }

    Assembly &FEAController::initialize()
    {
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
        const auto cpu = assembly._prepare_analysis();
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
