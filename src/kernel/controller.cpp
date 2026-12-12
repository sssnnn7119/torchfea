#include "controller.h"

#include "assembly/assembly.h"
#include "serialization/archive.h"
#include "serialization/definition.h"

#include <limits>
#include <utility>

namespace torchfea
{
    namespace
    {
        constexpr std::string_view model_format = "TorchFEA.Model.1";
    }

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
        const auto names = solver.get_step_names();
        steps.integer(names.size());
        for (const auto &name : names)
        {
            steps.condition(solver.get_step(name));
            steps.text(solver.get_parent(name).value_or(""));
        }
        archive::save(p_path, {{"format", model_format}, {"definition", definition},
                               {"solver", settings.m_data}, {"work_conditions", steps.m_data}});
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

        auto controller = std::make_shared<FEAController>(archive::read_definition(data.at("definition")), options);
        archive::Reader steps(data.at("work_conditions"));
        const auto count = steps.count();
        for (size_t i = 0; i < count; ++i)
        {
            auto step = steps.condition();
            const auto parent = steps.text();
            TORCH_CHECK(parent.empty() == (i == 0), "Invalid parent for work condition ", step.m_name);
            controller->get_solver().add_step(std::move(step), parent.empty() ? std::nullopt : std::optional(parent));
        }
        steps.finish();
        return controller;
    }

    Assembly &FEAController::build_assembly()
    {
        auto assembly = this->m_assembly_def.create_component();
        assembly->bind_parents();
        this->m_assembly = std::move(assembly);
        return *this->m_assembly;
    }

    Assembly &FEAController::initialize()
    {
        auto &assembly = this->build_assembly();
        const torch::NoGradGuard numeric_phase;
        assembly.build_runtimes(this->m_solver->get_options().m_worker_devices);
        return assembly;
    }

    std::vector<StaticResult> FEAController::solve(torch::Tensor p_gc0)
    {
        // Take the handle by value before replacing the assembly that may own the initial guess.
        auto &assembly = this->build_assembly();
        return this->m_solver->solve(assembly, std::move(p_gc0));
    }
}  // namespace torchfea
