#include "solver/static/solver.h"

#include "model/assembly/potential.h"
#include "solver/sparse_solver.h"
#include <cmath>
#include <chrono>
#include <iomanip>

namespace torchfea
{
    Vector StaticImplicitSolver::solve_adjoint(const Assembly &p_assembly, const Vector &p_gc,
                                               const Vector &p_objective_gc) const
    {
        if (p_objective_gc.size() != p_gc.size())
            throw std::invalid_argument("Invalid objective coordinate gradient");
        SparseSolver factor;
        {
            Potential potential(p_assembly);
            if (p_gc.size() != potential.size())
                throw std::invalid_argument("Equilibrium coordinate count does not match the model");
            factor.factorize(potential.evaluate(p_gc, true).m_tangent);
        }
        return factor.solve(-p_objective_gc);
    }

    Vector StaticImplicitSolver::get_sensitivity(const Assembly &p_assembly, const Vector &p_gc,
        const std::function<std::pair<Vector, Vector>()> &p_objective_derivatives,
        const std::function<Vector(const Vector &)> &p_work_derivative) const
    {
        const auto [objective_gc, objective_design] = p_objective_derivatives();
        const Vector adjoint = solve_adjoint(p_assembly, p_gc, objective_gc);
        const Vector work_design = p_work_derivative(adjoint);
        if (work_design.size() != objective_design.size())
            throw std::invalid_argument("Inconsistent design gradient dimensions");
        return objective_design + work_design;
    }

    StaticResult StaticImplicitSolver::solve(const Assembly &p_assembly,
                                             std::optional<std::reference_wrapper<std::ostream>> p_log) const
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
        SparseSolver linear_solver;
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
                result.m_total_time =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                for (const auto &load : p_assembly.m_loads)
                {
                    result.m_work_conditions.m_load_names.push_back(load.m_name);
                    result.m_work_conditions.m_load_values.push_back(load.m_value);
                }
                return result;
            }
            linear_solver.factorize(evaluation.m_tangent);
            const Vector step = linear_solver.solve(-evaluation.m_residual);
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
