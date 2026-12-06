#include "solver/dynamic/explicit.h"
#include "model/assembly.h"
#include "solver/iteration_output.h"
#include <iostream>
#include <ATen/core/grad_mode.h>
#include <cmath>

namespace torchfea
{
    Tensor DynamicExplicitSolver::inverse_lumped_mass(const Tensor &p_gc, const Tensor &p_indices, const Tensor &p_values)
    {
        const auto mass = at::zeros_like(p_gc).index_add(0, p_indices[1], p_values);
        return at::where(mass.abs() < 1e-12, at::ones_like(mass), mass).reciprocal();
    }

    double DynamicExplicitSolver::critical_timestep(double p_safety_factor)
    {
        return p_safety_factor * 5e-6;
    }

    DynamicExplicitSolver::DynamicExplicitSolver(double p_step, double p_end, double p_storage_interval)
        : m_step(p_step), m_end(p_end), m_storage_interval(p_storage_interval) {}

    ExplicitResult DynamicExplicitSolver::solve(const Assembly &p_assembly, const Tensor &p_gc,
                                                 const Tensor &p_velocity, const Tensor &p_inverse_mass,
                                                 double p_next_storage) const
    {
        TORCH_CHECK_VALUE(std::isfinite(m_step) && m_step > 0 && std::isfinite(m_end) &&
                              std::isfinite(m_storage_interval),
                          "Invalid explicit time controls");
        TORCH_CHECK_VALUE(p_gc.sizes() == p_velocity.sizes() && p_gc.sizes() == p_inverse_mass.sizes() &&
                              p_gc.dim() == 1 && p_gc.numel() == reduced_size(p_assembly),
                          "Invalid initial dynamic state");
        const auto started = SolverClock::now();
        const auto nodes = points(p_assembly.m_instance.m_part->m_nodes);
        const auto loads = at::tensor(p_assembly.load_parameters(), at::kDouble);
        auto acceleration = [&](const Tensor &gc) {
            at::AutoGradMode grad(true);
            auto position = gc.detach().requires_grad_(true);
            return (-p_inverse_mass * p_assembly.assemble_force(position, nodes, loads)).detach();
        };
        auto current_acceleration = acceleration(p_gc);
        auto half_velocity = p_velocity - 0.5 * m_step * current_acceleration;
        std::vector<Tensor> positions{p_gc}, velocities{p_velocity}, accelerations{current_acceleration};
        std::vector<double> times{0.};
        int64_t iteration = 0;
        const double first_storage = p_next_storage;
        double time = 0;
        while (time < m_end)
        {
            const auto next_half = half_velocity + m_step * current_acceleration;
            // The reference integrator uses the last stored coordinate even when storage skips a step.
            const auto position = positions.back() + m_step * next_half;
            current_acceleration = acceleration(position);
            time += m_step;
            if (time >= p_next_storage || time >= m_end)
            {
                positions.push_back(position);
                velocities.push_back(0.5 * (next_half + half_velocity));
                accelerations.push_back(current_acceleration);
                times.push_back(time);
                p_next_storage += m_storage_interval;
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
        const double next_storage = first_storage + (times.size() - 1) * m_storage_interval;
        DynamicResult history;
        history.m_total_time = total_time;
        history.m_coordinates = std::move(positions);
        history.m_velocities = std::move(velocities);
        history.m_accelerations = std::move(accelerations);
        history.m_times = std::move(times);
        return {std::move(history), next_storage};
    }
} // namespace torchfea
