#pragma once
#include <string>
#include <filesystem>
namespace torchfea
{
    class FeaInp
    {
      public:
        std::string m_text;
        /// Reads an Abaqus input deck.
        /// @param[in] p_path Filesystem path to the native input or archive.
        /// @return Owned source text.
        static FeaInp read(const std::filesystem::path &p_path);
    };
} // namespace torchfea
