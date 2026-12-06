#include "solver/dynamic/implicit.h"
#include "model/assembly/potential.h"
#include "solver/sparse_solver.h"
#include "solver/iteration_output.h"
#include <iostream>
#include <torch/library.h>

namespace torchfea
{
    namespace
    {
        /// Builds a sparse mass matrix from coordinate entries.
        ///
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_values Values corresponding to the entries in index order.
        /// @param[in] p_size Receives the number of entries required.
        /// @return Sparse mass matrix from coordinate entries.
        Sparse mass_matrix(const Tensor &p_indices, const Tensor &p_values, int p_size)
        {
            auto indices = p_indices.to(at::kLong).contiguous();
            auto values = p_values.to(at::kDouble).contiguous();
            TORCH_CHECK(indices.device().is_cpu() && values.device().is_cpu() && indices.dim() == 2 &&
                            indices.size(0) == 2 && values.dim() == 1 && indices.size(1) == values.numel(),
                        "Invalid mass matrix");
            const auto rows = indices.accessor<int64_t, 2>();
            const auto data = values.accessor<double, 1>();
            std::vector<Triplet> entries;
            entries.reserve(values.numel());
            for (int64_t i = 0; i < values.numel(); ++i)
            {
                TORCH_CHECK_INDEX(rows[0][i] >= 0 && rows[0][i] < p_size && rows[1][i] >= 0 &&
                                      rows[1][i] < p_size,
                                  "Mass index out of range");
                entries.emplace_back(rows[0][i], rows[1][i], data[i]);
            }
            Sparse result(p_size, p_size);
            result.setFromTriplets(entries.begin(), entries.end());
            return result;
        }

        /// Solves one implicit displacement increment.
        ///
        /// @param[in,out] p_potential Assembly potential supplying energy, residual and tangent.
        /// @param[in] p_previous State at the preceding step.
        /// @param[in] p_predictor Predicted generalized displacement for the time step.
        /// @param[in] p_inertia Effective mass operator for the time-discrete system.
        /// @param[in] p_iterations Number or limit of nonlinear iterations for this solve.
        /// @param[in] p_tolerance Residual tolerance for the equilibrium solve.
        /// @param[in,out] p_potential_energy Potential energy at the displacement iterate.
        /// @param[in,out] p_report_coordinates Coordinates retained for solver diagnostics.
        /// @return One implicit displacement increment.
        Vector displacement_step(Potential &p_potential, const Vector &p_previous, const Vector &p_predictor,
                                 const Sparse &p_inertia, int64_t p_iterations, double p_tolerance,
                                 double &p_potential_energy, std::optional<Vector> &p_report_coordinates)
        {
            auto current = p_previous;
            auto kinetic = [&](const Vector &value) {
                const Vector diff = value - p_predictor;
                return diff.dot(p_inertia * diff) / 2;
            };
            SparseSolver solver;
            int small_steps = 0;
            const auto started = SolverClock::now();
            for (int64_t iteration = 0; iteration <= p_iterations; ++iteration)
            {
                const auto step_start = SolverClock::now();
                auto state = p_potential.evaluate(current, true);
                state.m_residual += p_inertia * (current - p_predictor);
                state.m_tangent += p_inertia;
                const auto assembled = SolverClock::now();
                auto step = solver.newton_step(state.m_tangent, state.m_residual);
                const auto solved = SolverClock::now();
                const double error = state.m_residual.lpNorm<Eigen::Infinity>();
                const double length = step.lpNorm<Eigen::Infinity>();
                double slope = step.dot(state.m_residual);
                if (slope > 0)
                {
                    std::cout << "the newton dirction is not the decrease direction" << std::endl;
                    step = -step;
                    slope = -slope;
                }
                const double initial = state.m_energy + kinetic(current);
                Vector trial;
                double alpha = 1, trial_potential = state.m_energy, energy = initial;
                for (; alpha >= 1e-12; alpha *= 0.5)
                {
                    trial = current + alpha * step;
                    trial_potential = p_potential.evaluate(trial, false).m_energy;
                    energy = trial_potential + kinetic(trial);
                    if (std::isfinite(energy) && energy <= initial + 0.3 * alpha * slope &&
                        alpha * length <= 1e10)
                        break;
                }
                if (alpha < 1e-12)
                {
                    TORCH_CHECK(error <= p_tolerance, "Newmark line search failed");
                    return current;
                }
                small_steps = alpha < 0.01 ? small_steps + 1 : std::max(0, small_steps - 5);
                if (small_steps > 10)
                {
                    TORCH_CHECK(error < 1e-3, "Newmark line search repeatedly accepted small increments");
                    std::cout << "low alpha, but convergence achieved" << std::endl;
                    p_report_coordinates = current;
                    return current;
                }
                p_potential_energy = trial_potential;
                current = std::move(trial);
                const auto finished = SolverClock::now();
                print_iteration(iteration + 1, alpha, elapsed(started, finished), energy, std::nullopt, error,
                                {elapsed(step_start, assembled), elapsed(assembled, solved),
                                 elapsed(solved, finished), elapsed(step_start, finished)});
                if (length < p_tolerance && error < p_tolerance)
                    return current;
            }
            std::cout << "maximum iteration reached" << std::endl;
            TORCH_CHECK(false, "Newmark iteration limit reached");
        }

        /// Updates the Newmark velocity and acceleration.
        ///
        /// @param[in] p_current State at the current iteration.
        /// @param[in] p_previous State at the preceding step.
        /// @param[in] p_velocity Current generalized velocity vector.
        /// @param[in] p_acceleration Current generalized acceleration vector.
        /// @param[in] p_step Integration step size.
        /// @param[in] p_beta Newmark displacement integration coefficient.
        /// @param[in] p_gamma Newmark velocity integration coefficient.
        /// @return Newmark velocity and acceleration.
        std::tuple<Tensor, Tensor> velocity_acceleration(const Tensor &p_current, const Tensor &p_previous,
                                                         const Tensor &p_velocity,
                                                         const Tensor &p_acceleration, double p_step,
                                                         double p_beta, double p_gamma)
        {
            const auto diff = p_current - p_previous;
            return {p_gamma / (p_beta * p_step) * diff + (1 - p_gamma / p_beta) * p_velocity +
                        p_step * (1 - p_gamma / (2 * p_beta)) * p_acceleration,
                    diff / (p_beta * p_step * p_step) - p_velocity / (p_beta * p_step) -
                        (1 / (2 * p_beta) - 1) * p_acceleration};
        }
        /// Contracts the velocity field with the mass matrix.
        ///
        /// @param[in] p_motion Motion.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_values Values corresponding to the entries in index order.
        /// @return Scalar kinetic energy of the supplied motion.
        Tensor kinetic_energy(const Tensor &p_motion, const Tensor &p_indices, const Tensor &p_values)
        {
            return (p_values * p_motion.index({p_indices[0]}) * p_motion.index({p_indices[1]}) / 2).sum();
        }
        /// Combines the mechanical tangent and Newmark inertia contribution.
        ///
        /// @param[in] p_residual Assembled residual in the current coordinate basis.
        /// @param[in] p_indices Zero-based indices into the corresponding data.
        /// @param[in] p_values Values corresponding to the entries in index order.
        /// @param[in] p_delta Increment in the generalized coordinates.
        /// @param[in] p_mass_indices Sparse row and column indices of the mass matrix.
        /// @param[in] p_mass_values Mass entries corresponding to the sparse indices.
        /// @param[in] p_step Integration step size.
        /// @param[in] p_beta Newmark displacement integration coefficient.
        /// @return Mechanical tangent and Newmark inertia contribution.
        std::tuple<Tensor, Tensor, Tensor> incremental_stiffness(
            const Tensor &p_residual, const Tensor &p_indices, const Tensor &p_values, const Tensor &p_delta,
            const Tensor &p_mass_indices, const Tensor &p_mass_values, double p_step, double p_beta)
        {
            const auto inertia = p_mass_values / (p_beta * p_step * p_step);
            return {p_residual.index_add(0, p_mass_indices[1], inertia * p_delta.index({p_mass_indices[0]})),
                    at::cat({p_indices, p_mass_indices}, 1), at::cat({p_values, inertia})};
        }
        /// Adds the Newmark inertia potential for a displacement relative to the predicted coordinates.
        /// @param[in] p_potential Mechanical potential at the current displacement.
        /// @param[in] p_current Current generalized coordinates.
        /// @param[in] p_predictor Predicted generalized coordinates.
        /// @param[in] p_indices Sparse mass indices.
        /// @param[in] p_values Sparse mass entries.
        /// @param[in] p_step Time step.
        /// @param[in] p_beta Newmark displacement coefficient.
        /// @return Incremental scalar potential.
        Tensor incremental_energy(const Tensor &p_potential, const Tensor &p_current,
                                  const Tensor &p_predictor, const Tensor &p_indices, const Tensor &p_values,
                                  double p_step, double p_beta)
        {
            return p_potential +
                   kinetic_energy(p_current - p_predictor, p_indices, p_values) / (p_beta * p_step * p_step);
        }
        TORCH_LIBRARY_FRAGMENT(torchfea, m)
        {
            m.def("incremental_energy",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(incremental_energy)));
            m.def("newmark_update", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd,
                                                    TORCH_FN(velocity_acceleration)));
            m.def("kinetic_energy",
                  torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(kinetic_energy)));
            m.def("incremental_stiffness", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd,
                                                           TORCH_FN(incremental_stiffness)));
        }
    } // namespace

    DynamicImplicitSolver::DynamicImplicitSolver(double p_step, double p_end, double p_beta, double p_gamma,
                                                int64_t p_iterations, double p_tolerance)
        : m_step(p_step), m_end(p_end), m_beta(p_beta), m_gamma(p_gamma),
          m_iterations(p_iterations), m_tolerance(p_tolerance) {}

    DynamicResult DynamicImplicitSolver::solve(const Assembly &p_assembly, const Tensor &p_gc,
                                                const Tensor &p_velocity, const Tensor &p_mass_indices,
                                                const Tensor &p_mass_values,
                                                const std::optional<Tensor> &p_assembly_gc) const
    {
        TORCH_CHECK_VALUE(std::isfinite(m_step) && m_step > 0 && std::isfinite(m_end) && m_beta > 0,
                          "Invalid implicit time controls");
        const auto started = SolverClock::now();
        auto potential = p_assembly.prepare_potential();
        TORCH_CHECK_VALUE(p_gc.dim() == 1 && p_gc.numel() == potential.size() &&
                              p_velocity.sizes() == p_gc.sizes() && p_gc.scalar_type() == at::kDouble &&
                              p_velocity.scalar_type() == at::kDouble && p_gc.device().is_cpu() &&
                              p_velocity.device().is_cpu(),
                          "Invalid initial dynamic state");
        auto coordinate = p_gc.contiguous(), speed = p_velocity.contiguous();
        Vector previous = Eigen::Map<const Vector>(coordinate.const_data_ptr<double>(), coordinate.numel());
        Vector velocity = Eigen::Map<const Vector>(speed.const_data_ptr<double>(), speed.numel());
        const auto mass = mass_matrix(p_mass_indices, p_mass_values, potential.size());
        SparseSolver solver;
        solver.factorize(mass);
        Vector acceleration;
        double potential_energy, report_error;
        {
            const auto initial_state = potential.evaluate(previous, true);
            acceleration = solver.solve(initial_state.m_residual);
            potential_energy = initial_state.m_energy;
            report_error = initial_state.m_residual.lpNorm<Eigen::Infinity>();
        }
        // The final residual in the original report refers to the coordinates stored on the assembly.
        std::optional<Vector> report_coordinates;
        if (p_assembly_gc)
        {
            const auto gc = p_assembly_gc->contiguous();
            TORCH_CHECK_VALUE(gc.device().is_cpu() && gc.scalar_type() == at::kDouble &&
                                  gc.sizes() == p_gc.sizes(),
                              "Invalid assembly coordinates");
            report_coordinates = Eigen::Map<const Vector>(gc.const_data_ptr<double>(), gc.numel());
        }
        const Sparse inertia = mass / (m_beta * m_step * m_step);
        auto tensor = [](const Vector &x) {
            return at::tensor(at::ArrayRef<double>(x.data(), x.size()), at::kDouble);
        };
        std::vector<Tensor> coordinates{coordinate}, velocities{speed}, accelerations{tensor(acceleration)};
        std::vector<double> times{0.};
        const auto initial_velocity = std::get<0>(velocity_acceleration(
            coordinate, coordinate, speed, accelerations.front(), m_step, m_beta, m_gamma));
        double last_energy =
            potential_energy + kinetic_energy(initial_velocity, p_mass_indices, p_mass_values).item<double>();
        SolverClock::time_point step_start;
        do
        {
            std::cout << "------------------------ FEA Step " << times.size()
                      << " ------------------------\ntime:" << fixed_decimal(times.back(), 8)
                      << ", deltaT:" << fixed_decimal(m_step, 8) << std::endl;
            step_start = SolverClock::now();
            const Vector predictor =
                previous + m_step * velocity + (m_step * m_step * (1 - 2 * m_beta) / 2) * acceleration;
            auto current = displacement_step(potential, previous, predictor, inertia, m_iterations,
                                             m_tolerance, potential_energy, report_coordinates);
            std::cout << "total_iter:" << times.size() - 1
                      << ", total_time:" << fixed_decimal(elapsed(step_start, SolverClock::now()))
                      << std::endl;
            coordinates.push_back(tensor(current));
            auto [v, a] =
                velocity_acceleration(coordinates.back(), coordinates[coordinates.size() - 2],
                                      velocities.back(), accelerations.back(), m_step, m_beta, m_gamma);
            const double energy =
                potential_energy + kinetic_energy(v, p_mass_indices, p_mass_values).item<double>();
            std::cout << "max_error:" << scientific_decimal(std::abs((energy - last_energy) / last_energy))
                      << "\n------------------------ FEA Continued ------------------------ \n"
                      << std::endl;
            last_energy = energy;
            velocities.push_back(v);
            accelerations.push_back(a);
            velocity = Eigen::Map<const Vector>(v.const_data_ptr<double>(), v.numel());
            acceleration = Eigen::Map<const Vector>(a.const_data_ptr<double>(), a.numel());
            previous = std::move(current);
            times.push_back(times.back() + m_step);
        } while (times.back() < m_end);
        std::cout << "total_time:" << fixed_decimal(elapsed(step_start, SolverClock::now())) << std::endl;
        if (report_coordinates)
            report_error = potential.evaluate(*report_coordinates, true).m_residual.lpNorm<Eigen::Infinity>();
        std::cout << "max_error:" << scientific_decimal(report_error)
                  << "\n------------------------ FEA Finished ------------------------ \n"
                  << std::endl;
        DynamicResult result;
        result.m_total_time = elapsed(started, SolverClock::now());
        result.m_coordinates = std::move(coordinates);
        result.m_velocities = std::move(velocities);
        result.m_accelerations = std::move(accelerations);
        result.m_times = std::move(times);
        return result;
    }
} // namespace torchfea
