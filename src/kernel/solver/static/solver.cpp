#include "solver/static/solver.h"
#include <torch/csrc/autograd/autograd.h>
#include <cmath>

namespace torchfea
{
    StaticImplicitSolver::StaticImplicitSolver(StaticOptions p_options) : m_options(p_options)
    {
        TORCH_CHECK(p_options.m_maximum_iteration > 0 && p_options.m_tolerance > 0 &&
                        0 < p_options.m_minimum_increment &&
                        p_options.m_minimum_increment <= p_options.m_initial_increment &&
                        p_options.m_initial_increment <= p_options.m_maximum_increment &&
                        p_options.m_maximum_increment <= 1 && 0 < p_options.m_cutback_factor &&
                        p_options.m_cutback_factor < 1 && p_options.m_growth_factor >= 1 &&
                        p_options.m_maximum_cutbacks >= 0,
                    "Invalid static options.");
    }
    std::vector<std::string> StaticImplicitSolver::get_step_names() const
    {
        std::vector<std::string> names;
        for (const auto &step : this->m_steps)
        {
            names.push_back(step.m_name);
        }
        return names;
    }
    std::optional<std::string> StaticImplicitSolver::get_parent(const std::string &p_name) const
    {
        const auto parent = this->m_parents.at(this->m_indices.at(p_name));
        return parent ? std::optional<std::string>(this->m_steps.at(*parent).m_name) : std::nullopt;
    }
    void StaticImplicitSolver::add_step(WorkCondition p_step, std::optional<std::string> p_parent)
    {
        TORCH_CHECK(!p_step.m_name.empty() && !this->m_indices.contains(p_step.m_name),
                    "Missing or duplicate step name.");
        std::optional<size_t> parent;
        if (p_parent)
        {
            parent = this->m_indices.at(*p_parent);
        }
        else if (!this->m_steps.empty())
        {
            parent = this->m_steps.size() - 1;
        }
        p_step.m_gc = torch::Tensor{};
        this->m_indices.emplace(p_step.m_name, this->m_steps.size());
        this->m_steps.push_back(std::move(p_step));
        this->m_parents.push_back(parent);
    }
    const WorkCondition &StaticImplicitSolver::get_step(const std::string &p_name) const
    {
        return this->m_steps.at(this->m_indices.at(p_name));
    }
    bool StaticImplicitSolver::_iterate(const AssemblyRuntime &p_runtime, torch::Tensor &p_gc) const
    {
        if (p_gc.numel() == 0)
        {
            return true;
        }
        for (int i = 0; i < this->m_options.m_maximum_iteration; ++i)
        {
            const auto system = p_runtime.assemble_gc_system(p_gc);
            if (system.m_force.abs().max().item<double>() <= this->m_options.m_tolerance)
            {
                return true;
            }
            auto factors = SparseSolver::from_coo(system.m_indices, system.m_values, p_gc.numel());
            auto direction = factors.solve(-system.m_force);
            auto slope = direction.dot(system.m_force).item<double>();
            if (slope > 0)
            {
                direction = -direction;
                slope = -slope;
            }
            if (!direction.isfinite().all().item<bool>())
            {
                return false;
            }
            const auto energy = p_runtime.total_potential_energy(p_gc).item<double>();
            double alpha = 1.;
            for (; alpha >= 1e-12; alpha *= .5)
            {
                const auto trial = p_gc + alpha * direction;
                const auto next = p_runtime.total_potential_energy(trial).item<double>();
                if (std::isfinite(next) && next <= energy + .3 * alpha * slope + 1e-15 * std::abs(energy))
                {
                    p_gc = trial;
                    break;
                }
            }
            if (alpha < 1e-12)
            {
                return false;
            }
        }
        return p_runtime.assemble_gc_force(p_gc).abs().max().item<double>() <= this->m_options.m_tolerance;
    }
    std::vector<StaticResult> StaticImplicitSolver::solve(AssemblyRuntime &p_runtime,
                                                          const torch::Tensor &p_gc0)
    {
        TORCH_CHECK(!this->m_steps.empty(), "Define a root work condition first.");
        const auto initial = p_gc0.defined() ? p_gc0 : p_runtime.get_initial_gc();
        p_runtime.gc_to_rgc(initial);
        this->m_runtime = &p_runtime;
        this->m_revision = p_runtime.get_revision();
        this->m_results.assign(this->m_steps.size(), {});
        for (auto &step : this->m_steps)
        {
            step.m_gc = torch::Tensor{};
        }
        for (size_t i = 0; i < this->m_steps.size(); ++i)
        {
            auto &step = this->m_steps[i];
            const auto parent = this->m_parents[i] ? &this->m_steps.at(*this->m_parents[i]) : nullptr;
            if (parent && !parent->m_gc.defined())
            {
                continue;
            }
            auto &result = this->m_results[i];
            result.m_gc = (parent ? parent->m_gc : initial).detach().clone();
            auto increment = this->m_options.m_initial_increment;
            int cutbacks = 0;
            while (result.m_factor < 1.)
            {
                const auto trial_factor = std::min(1., result.m_factor + increment);
                p_runtime.apply(parent, step, trial_factor);
                auto gc = result.m_gc;
                bool accepted = false;
                {
                    torch::NoGradGuard guard;
                    try
                    {
                        accepted = this->_iterate(p_runtime, gc);
                    }
                    catch (const std::runtime_error &)
                    {
                        accepted = false;
                    }
                }
                if (accepted)
                {
                    result.m_gc = gc;
                    result.m_factor = trial_factor;
                    cutbacks = 0;
                    increment = std::min(this->m_options.m_maximum_increment,
                                         increment * this->m_options.m_growth_factor);
                }
                else
                {
                    increment = (trial_factor - result.m_factor) * this->m_options.m_cutback_factor;
                    if (++cutbacks > this->m_options.m_maximum_cutbacks ||
                        increment < this->m_options.m_minimum_increment)
                    {
                        break;
                    }
                }
            }
            p_runtime.apply(parent, step, result.m_factor);
            result.m_converged = result.m_factor == 1.;
            if (result.m_converged)
            {
                step.m_gc = result.m_gc.clone();
            }
        }
        return this->m_results;
    }
    torch::Tensor StaticImplicitSolver::get_sensitivity(
        AssemblyRuntime &p_runtime, const std::string &p_name, const torch::Tensor &p_design,
        const std::function<torch::Tensor(const AssemblyRuntime &, const torch::Tensor &)> &p_objective)
    {
        const auto i = this->m_indices.at(p_name);
        TORCH_CHECK(this->m_runtime == &p_runtime && this->m_revision == p_runtime.get_revision() &&
                        i < this->m_results.size() && this->m_results[i].m_converged,
                    "Solve this model and step before sensitivity.");
        TORCH_CHECK(p_design.requires_grad(), "The design tensor must require gradients.");
        auto &result = this->m_results[i];
        p_runtime.apply(nullptr, this->m_steps[i], 1.);
        auto gc = result.m_gc.detach().clone().requires_grad_(true);
        const auto objective = p_objective(p_runtime, gc);
        TORCH_CHECK(objective.numel() == 1, "Expected a scalar objective.");
        const auto gradient = torch::autograd::grad({objective + gc.sum() * 0}, {gc}, {}, true).front();
        auto lagrangian = objective + p_design.sum() * 0;
        if (gc.numel())
        {
            if (!result.m_adjoint)
            {
                torch::NoGradGuard guard;
                const auto system = p_runtime.assemble_gc_system(gc);
                result.m_adjoint.reset(new SparseSolver(
                    SparseSolver::from_coo(system.m_indices.flip({0}), system.m_values, gc.numel())));
                result.m_adjoint->factorize();
            }
            const auto adjoint = result.m_adjoint->solve(gradient.detach()).detach();
            lagrangian = lagrangian - adjoint.dot(p_runtime.assemble_gc_force(gc));
        }
        return torch::autograd::grad({lagrangian}, {p_design}, {}, true).front();
    }
}  // namespace torchfea
