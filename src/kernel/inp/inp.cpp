#include "inp/inp.h"

#include "inp/parse.h"

#include <fstream>
#include <iterator>
#include <utility>

namespace torchfea::inp
{
    FeaInp FeaInp::from_inp(const std::filesystem::path &p_path)
    {
        std::ifstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path, std::ios::binary);
        const std::string source{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        return FeaInp(text::parse(source));
    }

    void FeaInp::to_inp(const std::filesystem::path &p_path) const
    {
        const auto source = this->m_content.to_text();
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(p_path, std::ios::binary);
        file.write(source.data(), static_cast<std::streamsize>(source.size()));
        file.close();
    }

    FeaInp::FeaInp(RecordList p_content) : m_content(std::move(p_content))
    {
    }
} // namespace torchfea::inp
