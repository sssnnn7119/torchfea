#include "arguments.h"

#include <stdexcept>

namespace torchfea::cli
{
    std::string utf8(const std::filesystem::path &p_path)
    {
        const auto text = p_path.u8string();
        return {text.begin(), text.end()};
    }

    Arguments parse_arguments(const std::vector<std::filesystem::path> &p_args)
    {
        Arguments args;
        /// @param[in] p_token Native command-line token.
        /// @return True for an option beginning with a dash.
        const auto is_option = [](const std::filesystem::path &p_token)
        { return !p_token.empty() && p_token.native().front() == '-'; };
#ifdef TORCHFEA_ENABLE_COMPAT
        if (!p_args.empty() && p_args.front() == "--convert")
        {
            if (p_args.size() != 3 || p_args[1].empty() || p_args[2].empty() || is_option(p_args[1]) ||
                is_option(p_args[2]))
            {
                throw std::invalid_argument("Expected --convert INPUT OUTPUT.");
            }
            args.m_convert = true;
            args.m_input = p_args[1];
            args.m_output = p_args[2];
            return args;
        }
#endif
        for (size_t i = 0; i < p_args.size(); ++i)
        {
            const auto &token = p_args[i];
            /// @return Next argument consumed as the current option's value.
            const auto value = [&]() -> const std::filesystem::path &
            {
                if (i + 1 == p_args.size() || is_option(p_args[i + 1]) || p_args[i + 1].empty())
                {
                    throw std::invalid_argument("Missing value for " + token.string());
                }
                return p_args[++i];
            };
            if (token == "-h" || token == "--help")
            {
                args.m_help = true;
            }
            else if (token == "--version")
            {
                args.m_version = true;
            }
            else if (token == "--info")
            {
                args.m_info = true;
            }
            else if (token == "--check")
            {
                args.m_check = true;
            }
            else if (token == "--step")
            {
                args.m_steps.insert(utf8(value()));
            }
            else if (token == "--initial-guess")
            {
                const auto root = utf8(value());
                if (!args.m_initial_guesses.emplace(root, value()).second)
                {
                    throw std::invalid_argument("Duplicate initial guess for root: " + root);
                }
            }
            else if (token == "--verbose")
            {
                args.m_verbose = true;
            }
            else if (token == "--quiet")
            {
                args.m_quiet = true;
            }
            else if (token == "-o" || token == "--output")
            {
                args.m_output = value();
            }
            else if (token == "--log")
            {
                args.m_log = value();
            }
            else if (token == "--export")
            {
                if (value() != "vtu")
                {
                    throw std::invalid_argument("Only --export vtu is supported.");
                }
                args.m_vtu = true;
            }
            else if (token == "--device" || token == "--devices" || token == "-d")
            {
                do
                {
                    const auto device = value().string();
                    if (device != "cpu" && device != "cuda" &&
                        !(device.starts_with("cuda:") && device.size() > 5 &&
                          device.find_first_not_of("0123456789", 5) == std::string::npos))
                    {
                        throw std::invalid_argument("Expected cpu, cuda or cuda:N.");
                    }
                    args.m_devices.push_back(device);
                } while (token != "--device" && i + 1 < p_args.size() && !is_option(p_args[i + 1]) &&
                         (!args.m_input.empty() || p_args[i + 1].extension() != ".tfea"));
            }
            else if (is_option(token))
            {
                throw std::invalid_argument("Unknown option " + token.string());
            }
            else if (!args.m_input.empty())
            {
                throw std::invalid_argument("Provide exactly one model.");
            }
            else
            {
                args.m_input = token;
            }
        }
        if (args.m_help || args.m_version)
        {
            return args;
        }
        if (args.m_input.empty())
        {
            throw std::invalid_argument("Provide a .tfea model.");
        }
        const bool solve_only = args.m_vtu || !args.m_steps.empty() || !args.m_initial_guesses.empty();
        if ((args.m_quiet && args.m_verbose) || (args.m_info && args.m_check) ||
            (solve_only && (args.m_info || args.m_check)))
        {
            throw std::invalid_argument("Conflicting options.");
        }
        if (args.m_output.empty())
        {
            args.m_output = args.m_input.parent_path() / args.m_input.stem();
        }
        if (args.m_log.empty())
        {
            args.m_log = args.m_output / args.m_input.stem();
            args.m_log += ".log";
        }
        return args;
    }
} // namespace torchfea::cli
