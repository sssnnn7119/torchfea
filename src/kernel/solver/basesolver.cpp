#include "solver/basesolver.h"
#include "model/assembly.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>

namespace torchfea
{
    void BaseSolver::initialize(const Assembly &assembly)
    {
        this->assembly = std::cref(assembly);
    }

    std::map<std::string, c10::IValue> BaseSolver::_serialize() const
    {
        return {};
    }

    int BaseSolver::reduced_size(const Assembly &p_assembly)
    {
        return ReducedCoordinates(p_assembly).size();
    }

    double BaseSolver::elapsed(SolverClock::time_point p_start, SolverClock::time_point p_end)
    {
        return std::chrono::duration<double>(p_end - p_start).count();
    }

    std::string BaseSolver::fixed_decimal(double p_value, int p_precision)
    {
        std::ostringstream output;
        output.imbue(std::locale::classic());
        output << std::fixed << std::setprecision(p_precision) << p_value;
        return output.str();
    }

    std::string BaseSolver::scientific_decimal(double p_value)
    {
        if (std::isnan(p_value))
            return "nan";
        std::ostringstream output;
        output.imbue(std::locale::classic());
        output << std::scientific << std::setprecision(4) << p_value;
        return output.str();
    }

    void BaseSolver::print_iteration_row(int64_t p_iteration, std::initializer_list<IterationColumn> p_columns)
    {
        const auto append_centered = [](std::string &p_output, std::string_view p_text, std::size_t p_width) {
            const auto padding = std::max(p_width, p_text.size()) - p_text.size();
            p_output.append(padding / 2, ' ');
            p_output.append(p_text);
            p_output.append(padding - padding / 2, ' ');
        };
        std::string header, row;
        for (const auto &[title, value, width] : p_columns)
        {
            append_centered(header, title, width);
            append_centered(row, value, width);
        }
        const std::string prefix = p_iteration > 1 ? "\033[1A\033[1A\033[K" : "";
        std::cout << (prefix + header + '\n' + row + '\n') << std::flush;
    }
} // namespace torchfea
