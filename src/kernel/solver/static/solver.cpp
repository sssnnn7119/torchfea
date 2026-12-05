#include "solver/static/solver.h"

#include "model/assembly/potential.h"
#include "solver/static/pressure_adjoint.h"
#include <cmath>
#include <chrono>
#include <iomanip>

namespace torchfea
{
    StaticResult StaticImplicitSolver::solve(const Assembly &p_assembly,
                                             std::optional<std::reference_wrapper<std::ostream>> p_log,
                                             bool p_keep_adjoint) const
    {
        if (!p_assembly.m_instance.m_part || (!std::isfinite(m_tolerance) || m_tolerance <= 0) ||
            m_max_iterations < 1)
        {
            throw std::invalid_argument("Invalid static solve configuration");
        }
        const auto started = std::chrono::steady_clock::now();
        Potential potential(p_assembly);
        Vector coordinates = Vector::Zero(potential.size());
        if (!coordinates.size())
        {
            throw std::invalid_argument("No free coordinates");
        }
        auto state = std::make_shared<PressureAdjoint>();
        for (int iteration = 0; iteration <= m_max_iterations; ++iteration)
        {
            auto evaluation = potential.evaluate(coordinates, true);
            const double error = evaluation.m_residual.lpNorm<Eigen::Infinity>();
            if (p_log)
            {
                p_log->get() << std::setprecision(12) << "iteration " << iteration << "  energy "
                             << evaluation.m_energy << "  max|R| " << error << std::endl;
            }
            if (!evaluation.m_residual.allFinite() || !std::isfinite(evaluation.m_energy))
            {
                throw std::runtime_error("Nonfinite equilibrium state");
            }
            if (error <= m_tolerance)
            {
                StaticResult result;
                result.m_generalized_coordinates.assign(coordinates.begin(), coordinates.end());
                auto displacement =
                    (potential.positions(coordinates) - points(p_assembly.m_instance.m_part->m_nodes))
                        .contiguous();
                result.m_displacement.resize(displacement.size(0));
                const auto values = displacement.accessor<double, 2>();
                for (size_t node = 0; node < result.m_displacement.size(); ++node)
                {
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        result.m_displacement[node][axis] = values[node][axis];
                    }
                }
                result.m_energy = evaluation.m_energy;
                result.m_residual = error;
                result.m_iterations = iteration;
                if (p_keep_adjoint)
                {
                    state->m_solver.factorize(evaluation.m_tangent);
                    state->m_map = std::move(evaluation.m_map);
                    state->m_load_derivative = std::move(evaluation.m_load_derivative);
                    result.m_adjoint = state;
                }
                result.m_total_time =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                for (const auto &pressure : p_assembly.m_loads)
                {
                    result.m_pressures.push_back(pressure.m_value);
                }
                return result;
            }
            state->m_solver.factorize(evaluation.m_tangent);
            const Vector step = state->m_solver.solve(-evaluation.m_residual);
            bool accepted = false;
            const double slope = evaluation.m_residual.dot(step);
            for (double alpha = 1; alpha >= 1. / 65536; alpha *= 0.5)
            {
                Vector trial = coordinates + alpha * step;
                double energy = potential.evaluate(trial, false).m_energy;
                const double roundoff =
                    32 * std::numeric_limits<double>::epsilon() * (1 + std::abs(evaluation.m_energy));
                if (std::isfinite(energy) &&
                    energy <= evaluation.m_energy + std::min(0., 1e-4 * alpha * slope) + roundoff)
                {
                    coordinates = std::move(trial);
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
            {
                throw std::runtime_error("Newton line search failed");
            }
        }
        throw std::runtime_error("Static equilibrium did not converge");
    }

} // namespace torchfea
