#include "application.h"

#include "controller.h"
#include "logging.h"
#include "vtu.h"

#ifdef TORCHFEA_ENABLE_COMPAT
#include "compat/legacy_model.h"
#endif

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <utility>

namespace torchfea::cli
{
    namespace
    {
        /// @param[in] p_text UTF-8 field value.
        /// @return Quoted and escaped JSON string.
        std::string json(const std::string &p_text)
        {
            std::ostringstream stream;
            stream << '"' << std::hex << std::setfill('0');
            for (const unsigned char c : p_text)
            {
                if (c < 32)
                {
                    stream << "\\u" << std::setw(4) << static_cast<int>(c);
                }
                else
                {
                    if (c == '"' || c == '\\')
                    {
                        stream << '\\';
                    }
                    stream << c;
                }
            }
            stream << '"';
            return stream.str();
        }

        /// @param[in] p_names Step names in solver order.
        /// @return Portable file stems unique even on case-insensitive filesystems.
        std::vector<std::string> file_stems(const std::vector<std::string> &p_names)
        {
            const std::string allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-";
            std::set<std::string> used;
            std::vector<std::string> stems;
            for (const auto &name : p_names)
            {
                auto key = name;
                for (auto &c : key)
                {
                    if (c >= 'A' && c <= 'Z')
                    {
                        c += 'a' - 'A';
                    }
                }
                const auto base = key.substr(0, key.find('.'));
                const bool reserved = base == "con" || base == "nul" || base == "prn" || base == "aux" ||
                                      (base.size() == 4 && (base.starts_with("com") || base.starts_with("lpt")) &&
                                       base[3] >= '0' && base[3] <= '9');
                if (!reserved && !name.empty() && name.size() <= 120 && name.front() != '.' && name.back() != '.' &&
                    name.find_first_not_of(allowed) == std::string::npos && used.insert(key).second)
                {
                    stems.push_back(name);
                }
                else
                {
                    auto fallback = "step-" + std::to_string(stems.size() + 1);
                    while (!used.insert(fallback).second)
                    {
                        fallback += "_";
                    }
                    stems.push_back(fallback);
                }
            }
            return stems;
        }

        /// Prints stored mesh sizes, solver settings and the stored step tree.
        /// @param[in] p_controller Model loaded for inspection.
        void print_info(const FEAController &p_controller)
        {
            const auto &model = p_controller.get_definition();
            const auto &solver = p_controller.get_solver();
            const auto &options = solver.get_options();
            std::cout << "TorchFEA " TORCHFEA_VERSION "\nParts: " << model.get_parts().size()
                      << "\nInstances: " << model.get_instances().size()
                      << "\nReference points: " << model.get_reference_points().size()
                      << "\nLoads: " << model.get_loads().size() << "\nConstraints: " << model.get_constraints().size()
                      << "\nBoundaries: " << model.get_boundaries().size() << "\n\nStored mesh\n";
            for (const auto &[name, part] : model.get_parts())
            {
                const auto &nodes = part->m_parameters.m_nodes;
                std::cout << "  " << name << "  nodes=" << (nodes.defined() ? nodes.size(0) : 0)
                          << "  order=" << static_cast<int>(part->m_order) << '\n';
                for (const auto &[block, element] : part->get_elements())
                {
                    const auto &rows = element->m_elems;
                    std::cout << "    " << block << "  elements=" << rows.size();
                    if (!rows.empty())
                    {
                        std::cout << "  C3D" << rows.front().size();
                    }
                    std::cout << '\n';
                }
            }
            std::cout << "\nWork conditions: " << solver.get_step_count() << '\n';
            for (const auto &name : solver.get_step_names())
            {
                std::cout << "  " << name;
                if (const auto parent = solver.get_parent(name))
                {
                    std::cout << "  <- " << *parent;
                }
                std::cout << '\n';
            }
            std::cout << "\nStaticImplicitSolver  tolerance=" << options.m_tolerance
                      << "\nWorkers: " << options.m_worker_devices.size();
            for (const auto &device : options.m_worker_devices)
            {
                std::cout << ' ' << device;
            }
            std::cout << '\n';
        }

        /// Checks the mesh and each stored work condition on CPU.
        /// @param[in,out] p_controller Model receiving prepared geometry and trial loads.
        void check_model(FEAController &p_controller)
        {
            const auto &solver = p_controller.get_solver();
            auto &assembly = p_controller.initialize();
            const torch::NoGradGuard numeric_phase;
            assembly.prepare();
            for (const auto &name : solver.get_step_names())
            {
                const auto parent = solver.get_parent(name);
                assembly.apply(parent ? &solver.get_step(*parent) : nullptr, solver.get_step(name), 1.);
            }
            std::cout << "Checked cpu  RGC=" << assembly.get_num_rgc_dofs() << "  GC=" << assembly.get_num_gc_dofs()
                      << "  Work conditions: " << solver.get_step_count() << '\n';
        }

        /// Selects complete loading paths and supplies initial displacements to their roots.
        /// @param[in,out] p_controller Loaded model with the requested worker devices.
        /// @param[in] p_args Target names and root result files for this run.
        /// @return True when all requested steps and initial guesses are valid.
        bool configure_solver(FEAController &p_controller, const Arguments &p_args)
        {
            const auto &source = p_controller.get_solver();
            const auto names = source.get_step_names();
            const std::set<std::string> known(names.begin(), names.end());
            std::set<std::string> selected;
            for (const auto &target : p_args.m_steps)
            {
                if (!known.contains(target))
                {
                    std::cerr << "torchfea: Unknown work condition: " << target << '\n';
                    return false;
                }
                // Stop at the first shared ancestor already included by another target.
                auto step = target;
                while (selected.insert(step).second)
                {
                    const auto parent = source.get_parent(step);
                    if (!parent)
                    {
                        break;
                    }
                    step = *parent;
                }
            }

            InitialGC guesses;
            for (const auto &[root, path] : p_args.m_initial_guesses)
            {
                if (!known.contains(root) || (!selected.empty() && !selected.contains(root)) || source.get_parent(root))
                {
                    std::cerr << "torchfea: --initial-guess requires a selected root work condition: " << root << '\n';
                    return false;
                }
                auto result = StaticResult::load(path);
                if (!result.m_converged)
                {
                    std::cerr << "torchfea: Unknown result type in " << utf8(path) << '\n';
                    return false;
                }
                guesses.emplace(root, std::move(result.m_gc));
            }

            // Registration order places each parent before its children and fixes the report order.
            if (!selected.empty())
            {
                auto solver = std::make_unique<StaticImplicitSolver>(source.get_options());
                for (const auto &name : names)
                {
                    if (selected.contains(name))
                    {
                        solver->add_step(source.get_step(name), source.get_parent(name));
                    }
                }
                p_controller.set_solver(std::move(solver));
            }
            p_controller.get_solver().set_initial_guess(std::move(guesses));
            return true;
        }

        /// Checks that a destination is free of files, directories and symlinks.
        /// @param[in] p_path Destination for a new archive, summary or grid.
        /// @throws std::runtime_error If the path already exists.
        void check_output_file(const std::filesystem::path &p_path)
        {
            if (std::filesystem::symlink_status(p_path).type() != std::filesystem::file_type::not_found)
            {
                throw std::runtime_error("Output exists: " + utf8(p_path));
            }
        }

        /// Prepares the log and checks all output paths before solving.
        /// @param[in] p_args Model path and output options.
        /// @param[in] p_stems Unique filenames for the requested steps.
        void prepare_output(const Arguments &p_args, const std::vector<std::string> &p_stems)
        {
            namespace fs = std::filesystem;
            fs::create_directories(p_args.m_output);
            if (p_args.m_log.has_parent_path())
            {
                fs::create_directories(p_args.m_log.parent_path());
            }
            if (fs::exists(p_args.m_log))
            {
                if (fs::equivalent(p_args.m_input, p_args.m_log))
                {
                    throw std::runtime_error("Choose a log path separate from the model.");
                }
                for (const auto &[root, path] : p_args.m_initial_guesses)
                {
                    if (fs::equivalent(path, p_args.m_log))
                    {
                        throw std::runtime_error("Choose a log path separate from the initial guess for " + root + ".");
                    }
                }
            }
            const auto level = p_args.m_quiet ? LogLevel::error : p_args.m_verbose ? LogLevel::debug : LogLevel::info;
            enable_logging(level, p_args.m_log, LogLevel::debug);
            check_output_file(p_args.m_output / "summary.json");
            for (const auto &stem : p_stems)
            {
                check_output_file(p_args.m_output / (stem + ".tres"));
                if (p_args.m_vtu)
                {
                    check_output_file(p_args.m_output / (stem + ".vtu"));
                }
            }
        }

        /// Saves converged equilibria and reports the status of every step.
        /// @param[in] p_args Input and output paths and export options.
        /// @param[in,out] p_controller Solved model prepared on CPU for optional grid export.
        /// @param[in] p_results Results in step order.
        /// @param[in] p_stems Unique filenames in the same order.
        /// @param[in] p_seconds Elapsed solver time in seconds.
        /// @return Zero when every step converges, three otherwise.
        int save_results(const Arguments &p_args, FEAController &p_controller,
                         const std::vector<StaticResult> &p_results, const std::vector<std::string> &p_stems,
                         const double p_seconds)
        {
            const auto &solver = p_controller.get_solver();
            const bool complete =
                std::all_of(p_results.begin(), p_results.end(), [](const auto &p_step) { return p_step.m_converged; });
            std::ostringstream report;
            report << std::boolalpha << std::setprecision(17)
                   << "{\n  \"version\": \"" TORCHFEA_VERSION "\",\n  \"model\": " << json(utf8(p_args.m_input))
                   << ",\n  \"success\": " << complete << ",\n  \"elapsed_seconds\": " << p_seconds
                   << ",\n  \"steps\": [";
            for (size_t i = 0; i < p_results.size(); ++i)
            {
                const auto &result = p_results[i];
                const auto &name = result.m_work_condition.m_name;
                const auto parent = solver.get_parent(name);
                report << (i ? ",\n" : "\n") << "    {\"name\": " << json(name)
                       << ", \"parent\": " << (parent ? json(*parent) : "null")
                       << ", \"converged\": " << result.m_converged;
                if (!result.m_converged)
                {
                    const bool skipped = parent && !solver.get_result(*parent).m_converged;
                    report << ", \"status\": " << json(skipped ? "skipped" : "not_converged") << "}";
                    continue;
                }
                const auto file = p_stems[i] + ".tres";
                result.save(p_args.m_output / file);
                log_message(LogLevel::info, name + "  converged  " + file);
                report << ", \"status\": \"converged\", \"device\": " << json(result.m_execution_device.str())
                       << ", \"backend\": " << json(result.m_backend) << ", \"result\": " << json(file);
                if (p_args.m_vtu)
                {
                    report << ", \"vtu\": " << json(p_stems[i] + ".vtu");
                }
                report << "}";
            }
            // Prepare the CPU assembly once, when the first converged step needs postprocessing.
            if (p_args.m_vtu)
            {
                const torch::NoGradGuard numeric_phase;
                auto &assembly = p_controller.get_assembly();
                for (size_t i = 0; i < p_results.size(); ++i)
                {
                    if (p_results[i].m_converged)
                    {
                        if (!assembly.is_prepared())
                        {
                            assembly.prepare();
                        }
                        write_vtu(p_args.m_output / (p_stems[i] + ".vtu"), assembly, p_results[i]);
                    }
                }
            }
            const auto summary = p_args.m_output / "summary.json";
            std::ofstream file(summary, std::ios::binary);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file << report.str() << "\n  ]\n}\n";
            file.close();
            log_message(LogLevel::info, "Summary: " + utf8(summary));
            return complete ? 0 : 3;
        }
    } // namespace

    int run(const Arguments &p_args)
    {
#ifdef TORCHFEA_ENABLE_COMPAT
        if (p_args.m_convert)
        {
            const auto model = compat::load_legacy_model(p_args.m_input);
            try
            {
                check_output_file(p_args.m_output);
                model->save_model(p_args.m_output);
                std::cout << "Converted " << utf8(p_args.m_input) << " to " << utf8(p_args.m_output) << '\n';
                return 0;
            }
            catch (const std::exception &error)
            {
                std::cerr << "torchfea: " << error.what() << '\n';
                return 4;
            }
        }
#endif
        std::vector<torch::Device> devices;
        for (const auto &device : p_args.m_devices)
        {
            devices.emplace_back(device);
        }
        const auto controller = FEAController::load_model(p_args.m_input, devices);
        if (!controller)
        {
            std::cerr << "torchfea: Unknown model type in " << utf8(p_args.m_input) << '\n';
            return 2;
        }
        if (p_args.m_info)
        {
            print_info(*controller);
            return 0;
        }
        if (controller->get_solver().get_step_count() == 0)
        {
            throw std::runtime_error("The model contains no work conditions.");
        }
        if (p_args.m_check)
        {
            check_model(*controller);
            return 0;
        }

        if ((!p_args.m_steps.empty() || !p_args.m_initial_guesses.empty()) && !configure_solver(*controller, p_args))
        {
            return 2;
        }
        const auto stems = file_stems(controller->get_solver().get_step_names());
        int error_code = 4;
        try
        {
            prepare_output(p_args, stems);
            error_code = 1;
            log_message(LogLevel::info, "Solving " + utf8(p_args.m_input));
            const auto start = std::chrono::steady_clock::now();
            const auto results = controller->solve();
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            error_code = 4;
            return save_results(p_args, *controller, results, stems, elapsed.count());
        }
        catch (const std::exception &error)
        {
            std::cerr << "torchfea: " << error.what() << '\n';
            return error_code;
        }
    }
} // namespace torchfea::cli
