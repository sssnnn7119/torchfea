#include "legacy_model.h"

#include <iostream>

/// Converts a legacy NPZ model into a separate current-format archive.
/// @param[in] argc Argument count including the program name.
/// @param[in] argv Source and destination paths after the program name.
/// @return Zero on success, nonzero for invalid arguments or conversion failure.
int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::cerr << "Usage: torchfea_convert input.npz output.tfea\n";
        return 2;
    }
    try
    {
        const std::filesystem::path output(argv[2]);
        TORCH_CHECK(output.extension() == ".tfea" && !std::filesystem::exists(output),
                    "Choose a new .tfea output file: ", output);
        const auto model = torchfea::compat::load_legacy_model(argv[1]);
        model->save_model(output);
        std::cout << "Converted " << argv[1] << " to " << output << '\n';
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
