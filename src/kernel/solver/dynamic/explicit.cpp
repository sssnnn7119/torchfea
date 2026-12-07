#include "solver/dynamic/explicit.h"
#include "model/assembly.h"
#include <iostream>
#include <ATen/core/grad_mode.h>
#include <cmath>

namespace torchfea
{
    Tensor DynamicExplicitSolver::get_lumped_mass_inv(const Tensor &p_gc, const Tensor &p_indices, const Tensor &p_values)
    {
        const auto mass = at::zeros_like(p_gc).index_add(0, p_indices[1], p_values);
        return at::where(mass.abs() < 1e-12, at::ones_like(mass), mass).reciprocal();
    }

    double DynamicExplicitSolver::estimate_critical_timestep(double p_safety_factor)
    {
        return p_safety_factor * 5e-6;
    }

    DynamicExplicitSolver::DynamicExplicitSolver(double p_step, double p_end, double p_storage_interval)
        : _deltaT(p_step), _time_end(p_end), _time_per_storage(p_storage_interval) {}

    ExplicitResult DynamicExplicitSolver::solve(const Tensor &GC0,
                                                 const Tensor &p_velocity, const Tensor &p_inverse_mass,
                                                 double p_next_storage) const
    {
        TORCH_CHECK_VALUE(std::isfinite(_deltaT) && _deltaT > 0 && std::isfinite(_time_end) &&
                              std::isfinite(_time_per_storage),
                          "Invalid explicit time controls");
        TORCH_CHECK_VALUE(assembly.has_value(), "Initialize the solver before solving the model");
        auto potential = assembly->get().analysis_copy();
        potential.initialize_placed_mesh(false);
        TORCH_CHECK_VALUE(GC0.sizes() == p_velocity.sizes() && GC0.sizes() == p_inverse_mass.sizes() &&
                              GC0.dim() == 1 && GC0.numel() == potential.size(),
                          "Invalid initial dynamic state");
        const auto started = SolverClock::now();
        auto acceleration = [&](const Tensor &gc) {
            at::AutoGradMode grad(true);
            auto position = gc.detach().requires_grad_(true);
            return (-p_inverse_mass * potential.assemble_force(position)).detach();
        };
        auto current_acceleration = acceleration(GC0);
        auto half_velocity = p_velocity - 0.5 * _deltaT * current_acceleration;
        std::vector<Tensor> positions{GC0}, velocities{p_velocity}, accelerations{current_acceleration};
        std::vector<double> times{0.};
        int64_t iteration = 0;
        const double first_storage = p_next_storage;
        double time = 0;
        while (time < _time_end)
        {
            const auto next_half = half_velocity + _deltaT * current_acceleration;
            // The reference integrator uses the last stored coordinate even when storage skips a step.
            const auto position = positions.back() + _deltaT * next_half;
            current_acceleration = acceleration(position);
            time += _deltaT;
            if (time >= p_next_storage || time >= _time_end)
            {
                positions.push_back(position);
                velocities.push_back(0.5 * (next_half + half_velocity));
                accelerations.push_back(current_acceleration);
                times.push_back(time);
                p_next_storage += _time_per_storage;
            }
            half_velocity = next_half;
            if (++iteration % 100 == 0)
                std::cout << "Step: " << iteration << ", Time: " << scientific_decimal(time)
                          << " s, Max Disp: " << scientific_decimal(position.abs().max().item<double>())
                          << ", time_cost: " << fixed_decimal(elapsed(started, SolverClock::now())) << " s"
                          << std::endl;
        }
        const double total_time = elapsed(started, SolverClock::now());
        std::cout << "------------------------ Explicit FEA Finished ------------------------\n"
                  << "Total steps: " << iteration
                  << ", Total time: " << fixed_decimal(total_time) << " s"
                  << std::endl;
        const double next_storage = first_storage + (times.size() - 1) * _time_per_storage;
        DynamicResult history;
        history.total_time = total_time;
        history.GC_list = std::move(positions);
        history.GV_list = std::move(velocities);
        history.GA_list = std::move(accelerations);
        history.time_list = std::move(times);
        return {std::move(history), next_storage};
    }
} // namespace torchfea
