#include "application.h"

#include <torch/version.h>

#include <exception>
#include <iostream>

/// Runs one standalone TorchFEA command.
/// @param[in] p_argc Number of native arguments, including the executable.
/// @param[in] p_argv Command-line arguments in the platform's native encoding.
/// @return Process status listed in the command's help text.
#ifdef _WIN32
int wmain(const int p_argc, wchar_t **p_argv)
#else
int main(const int p_argc, char **p_argv)
#endif
{
    using namespace torchfea::cli;
    Arguments args;
    try
    {
        args = parse_arguments({p_argv + 1, p_argv + p_argc});
    }
    catch (const std::exception &error)
    {
        std::cerr << "torchfea: " << error.what() << " Try --help.\n";
        return 2;
    }
    try
    {
        if (args.m_help || args.m_version)
        {
            std::cout << "TorchFEA " TORCHFEA_VERSION " (built with LibTorch " TORCH_VERSION ")\n";
            if (args.m_help)
            {
                std::cout << "Usage: " TORCHFEA_CLI_NAME " MODEL.tfea [options]\n";
#ifdef TORCHFEA_ENABLE_COMPAT
                std::cout << "       " TORCHFEA_CLI_NAME " --convert INPUT OUTPUT\n"
                             "\n  --convert INPUT OUTPUT     Convert a legacy NPZ model to a new TFEA file\n";
#endif
                std::cout << R"(
  -o, --output DIR           Write results under DIR (default: MODEL/)
  -d, --devices DEV...       One worker per device, e.g. cpu cpu cuda:0 cuda:0
      --device DEV           Use one worker instead of the stored worker list
      --step NAME            Solve this step and its ancestors (repeat for more targets)
      --initial-guess ROOT FILE
                             Start a root from the GC in a .tres file (repeat for other roots)
      --export vtu           Export displacements, strain and stress to ParaView
      --log FILE             Append diagnostics to FILE (default: MODEL/MODEL.log)
      --verbose              Print detailed iteration records
      --quiet                Suppress solver progress
      --info                 Inspect the mesh, solver settings and work conditions
      --check                Check the mesh and all stored load steps on CPU
      --version              Print version
  -h, --help                 Print this help

Exit codes: 0 success, 1 input or solver error, 2 usage or unknown type, 3 incomplete, 4 output error.
)";
            }
            return 0;
        }
        return run(args);
    }
    catch (const std::exception &error)
    {
        std::cerr << "torchfea: " << error.what() << '\n';
        return 1;
    }
}
