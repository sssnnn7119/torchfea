#include "solver/dynamic/implicit.h"
#include "model/assembly.h"
#include "solver/sparse_solver.h"
#include <ATen/core/grad_mode.h>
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
        Tensor mass_matrix(const Tensor &p_indices, const Tensor &p_values, int p_size)
        {
            const auto indices = p_indices.to(at::kLong);
            const auto values = p_values.to(at::kDouble);
            TORCH_CHECK(indices.device().is_cpu() && values.device().is_cpu() && indices.dim() == 2 &&
                            indices.size(0) == 2 && values.dim() == 1 && indices.size(1) == values.numel(),
                        "Invalid mass matrix");
            TORCH_CHECK_INDEX((indices.ge(0) & indices.lt(p_size)).all().item<bool>(), "Mass index out of range");
            return at::sparse_coo_tensor(indices, values, {p_size, p_size}, values.options().layout(at::kSparse)).coalesce();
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

    void DynamicImplicitSolver::print_iteration(int64_t p_iteration, double p_alpha, double p_total, double p_energy,
                                                double p_error, const std::array<double, 4> &p_times)
    {
        print_iteration_row(p_iteration, {
            {"iter", std::to_string(p_iteration), 8},
            {"alpha", fixed_decimal(p_alpha), 8},
            {"total", fixed_decimal(p_total), 15},
            {"energy", scientific_decimal(p_energy), 15},
            {"error", scientific_decimal(p_error), 15},
            {"assemble", fixed_decimal(p_times[0]), 15},
            {"linearEQ", fixed_decimal(p_times[1]), 15},
            {"line search", fixed_decimal(p_times[2]), 15},
            {"step", fixed_decimal(p_times[3]), 15}});
    }

    Tensor DynamicImplicitSolver::_solve_iteration(Assembly &p_potential, const Tensor &p_previous,
                                                     const Tensor &p_predictor, const Tensor &p_inertia,
                                                     double &p_potential_energy,
                                                     std::optional<Tensor> &p_report_coordinates) const
    {
        auto current = p_previous;
        auto kinetic = [&](const Tensor &value) {
            const Tensor diff = value - p_predictor;
            return diff.dot(p_inertia.mm(diff.unsqueeze(1)).squeeze(1)).item<double>() / 2;
        };
        SparseSolver solver;
        int small_steps = 0;
        const auto started = SolverClock::now();
        for (int64_t iteration = 0; iteration <= maximum_iteration; ++iteration)
        {
            const auto step_start = SolverClock::now();
            const auto [mechanical_force, indices, values] = p_potential.assemble_Stiffness_Matrix(current);
            const auto residual = mechanical_force.cpu() + p_inertia.mm((current - p_predictor).unsqueeze(1)).squeeze(1);
            const auto mechanical = at::sparse_coo_tensor(indices, values, p_inertia.sizes(), values.options().layout(at::kSparse));
            const auto tangent = mechanical.cpu() + p_inertia;
            const auto potential = p_potential.potential_energy(current).item<double>();
            const auto assembled = SolverClock::now();
            auto step = solver.newton_step(tangent, residual);
            const auto solved = SolverClock::now();
            const double error = residual.abs().max().item<double>();
            const double length = step.abs().max().item<double>();
            double slope = step.dot(residual).item<double>();
            if (slope > 0)
            {
                std::cout << "the newton dirction is not the decrease direction" << std::endl;
                step = -step;
                slope = -slope;
            }
            const double initial = potential + kinetic(current);
            Tensor trial;
            double alpha = 1, trial_potential = potential, energy = initial;
            for (; alpha >= 1e-12; alpha *= 0.5)
            {
                trial = current + alpha * step;
                trial_potential = p_potential.potential_energy(trial).item<double>();
                energy = trial_potential + kinetic(trial);
                if (std::isfinite(energy) && energy <= initial + 0.3 * alpha * slope &&
                    alpha * length <= 1e10)
                    break;
            }
            if (alpha < 1e-12)
            {
                TORCH_CHECK(error <= tol_error, "Newmark line search failed");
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
            print_iteration(iteration + 1, alpha, elapsed(started, finished), energy, error,
                            {elapsed(step_start, assembled), elapsed(assembled, solved),
                             elapsed(solved, finished), elapsed(step_start, finished)});
            if (length < tol_error && error < tol_error)
                return current;
        }
        std::cout << "maximum iteration reached" << std::endl;
        TORCH_CHECK(false, "Newmark iteration limit reached");
    }

    DynamicImplicitSolver::DynamicImplicitSolver(double p_step, double p_end, double p_beta, double p_gamma,
                                                int64_t p_iterations, double p_tolerance)
        : _deltaT(p_step), _time_end(p_end), _beta(p_beta), _gamma(p_gamma),
          maximum_iteration(p_iterations), tol_error(p_tolerance) {}

    DynamicResult DynamicImplicitSolver::solve(const Tensor &GC0,
                                                const Tensor &p_velocity, const Tensor &p_mass_indices,
                                                const Tensor &p_mass_values,
                                                const std::optional<Tensor> &p_assembly_gc) const
    {
        TORCH_CHECK_VALUE(std::isfinite(_deltaT) && _deltaT > 0 && std::isfinite(_time_end) && _beta > 0,
                          "Invalid implicit time controls");
        const auto started = SolverClock::now();
        TORCH_CHECK_VALUE(assembly.has_value(), "Initialize the solver before solving the model");
        const at::NoGradGuard no_grad;
        auto potential = assembly->get().analysis_copy();
        potential.initialize_placed_mesh();
        TORCH_CHECK_VALUE(GC0.dim() == 1 && GC0.numel() == potential.size() &&
                              p_velocity.sizes() == GC0.sizes() && GC0.scalar_type() == at::kDouble &&
                              p_velocity.scalar_type() == at::kDouble && GC0.device().is_cpu() &&
                              p_velocity.device().is_cpu(),
                          "Invalid initial dynamic state");
        auto previous = GC0;
        auto velocity = p_velocity;
        const auto mass = mass_matrix(p_mass_indices, p_mass_values, potential.size());
        SparseSolver solver;
        solver.factorize(mass);
        const auto initial_residual = potential.assemble_force(previous);
        auto acceleration = solver.solve(initial_residual);
        auto potential_energy = potential.potential_energy(previous).item<double>();
        auto report_error = initial_residual.abs().max().item<double>();
        // The final residual in the original report refers to the coordinates stored on the assembly.
        auto report_coordinates = p_assembly_gc;
        if (report_coordinates)
        {
            TORCH_CHECK_VALUE(report_coordinates->device().is_cpu() &&
                                  report_coordinates->scalar_type() == at::kDouble &&
                                  report_coordinates->sizes() == GC0.sizes(),
                              "Invalid assembly coordinates");
        }
        const auto inertia = mass * (1 / (_beta * _deltaT * _deltaT));
        std::vector<Tensor> coordinates{previous}, velocities{velocity}, accelerations{acceleration};
        std::vector<double> times{0.};
        const auto initial_velocity = std::get<0>(velocity_acceleration(
            previous, previous, velocity, accelerations.front(), _deltaT, _beta, _gamma));
        double last_energy =
            potential_energy + kinetic_energy(initial_velocity, p_mass_indices, p_mass_values).item<double>();
        SolverClock::time_point step_start;
        do
        {
            std::cout << "------------------------ FEA Step " << times.size()
                      << " ------------------------\ntime:" << fixed_decimal(times.back(), 8)
                      << ", deltaT:" << fixed_decimal(_deltaT, 8) << std::endl;
            step_start = SolverClock::now();
            const Tensor predictor =
                previous + _deltaT * velocity + (_deltaT * _deltaT * (1 - 2 * _beta) / 2) * acceleration;
            auto current = _solve_iteration(potential, previous, predictor, inertia, potential_energy,
                                             report_coordinates);
            std::cout << "total_iter:" << times.size() - 1
                      << ", total_time:" << fixed_decimal(elapsed(step_start, SolverClock::now()))
                      << std::endl;
            coordinates.push_back(current);
            auto [v, a] =
                velocity_acceleration(coordinates.back(), coordinates[coordinates.size() - 2],
                                      velocities.back(), accelerations.back(), _deltaT, _beta, _gamma);
            const double energy =
                potential_energy + kinetic_energy(v, p_mass_indices, p_mass_values).item<double>();
            std::cout << "max_error:" << scientific_decimal(std::abs((energy - last_energy) / last_energy))
                      << "\n------------------------ FEA Continued ------------------------ \n"
                      << std::endl;
            last_energy = energy;
            velocities.push_back(v);
            accelerations.push_back(a);
            velocity = v;
            acceleration = a;
            previous = std::move(current);
            times.push_back(times.back() + _deltaT);
        } while (times.back() < _time_end);
        std::cout << "total_time:" << fixed_decimal(elapsed(step_start, SolverClock::now())) << std::endl;
        if (report_coordinates)
            report_error = potential.assemble_force(*report_coordinates).abs().max().item<double>();
        std::cout << "max_error:" << scientific_decimal(report_error)
                  << "\n------------------------ FEA Finished ------------------------ \n"
                  << std::endl;
        DynamicResult result;
        result.total_time = elapsed(started, SolverClock::now());
        result.GC_list = std::move(coordinates);
        result.GV_list = std::move(velocities);
        result.GA_list = std::move(accelerations);
        result.time_list = std::move(times);
        return result;
    }
} // namespace torchfea
