#include "fea_inp.h"
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace torchfea
{
    FeaInp FeaInp::read(const std::filesystem::path &p_path)
    {
        std::ifstream stream(p_path, std::ios::binary);
        if (!stream)
        {
            throw std::runtime_error("Cannot read " + p_path.string());
        }
        return {std::string(std::istreambuf_iterator<char>(stream), {})};
    }
} // namespace torchfea
