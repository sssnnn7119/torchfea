#pragma once
#include <filesystem>
#include <string>

namespace torchfea
{
    class FEAController;

    /// Owns the source of an Abaqus input deck.
    class FEA_INP
    {
      public:
        std::string m_text;
        /// Reads an Abaqus input deck.
        /// @param[in] p_path Input deck path.
        /// @return Owned source text.
        static FEA_INP read(const std::filesystem::path &p_path);
        /// Imports solid parts and places them in a native controller.
        /// @return Independent controller initialized from this document.
        FEAController to_controller() const;
        /// Uses the same mesh and section import as the native controller.
        /// @return JSON array of editable part definitions.
        std::string editable_parts() const;
    };
} // namespace torchfea
