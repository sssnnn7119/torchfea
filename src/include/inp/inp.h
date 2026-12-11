#pragma once

#include "controller.h"
#include "inp/records.h"

#include <filesystem>
#include <map>
#include <memory>
#include <string>

namespace torchfea::inp
{
    /// Source-preserving Abaqus document with solid-part conversion to the native model.
    class FeaInp
    {
    public:
        /// Takes ownership of an editable document's records.
        ///
        /// @param[in] p_content Ordered keyword records; omission creates an empty document.
        explicit FeaInp(RecordList p_content = {});

        /// Borrows the document records for editing and subsequent INP output.
        ///
        /// @return Records borrowed until document destruction or replacement.
        RecordList &get_content();

        /// Borrows the document records for read-only inspection.
        ///
        /// @return Records borrowed until document destruction or replacement.
        const RecordList &get_content() const;

        /// Reads an Abaqus input deck, preserving unchanged records and unknown keywords.
        ///
        /// @param[in] p_path Source INP file; failure to read raises std::ios_base::failure.
        /// @return Parsed editable document retaining the original text.
        static FeaInp from_inp(const std::filesystem::path &p_path);

        /// Converts solid parts, sections, named selections and supported materials.
        ///
        /// @return Independently owned CPU float64 parts, ready for placement and runtime preparation.
        std::map<std::string, std::shared_ptr<torchfea::Part>> to_parts() const;

        /// Imports parts into a controller with optional identity placements.
        ///
        /// @param[in] p_create_instance Create one identity-transform instance per imported part.
        /// @param[in] p_options Static solver settings for the new controller.
        /// @param[in] p_device Calculation device for prepared runtimes.
        /// @return Controller owning the parts, assembly and solver; define work conditions before solving.
        std::unique_ptr<FEAController> to_controller(bool p_create_instance = true,
                                                     StaticOptions p_options = {},
                                                     torch::Device p_device = torch::kCPU) const;

        /// Writes the document, preserving the source text of unchanged records.
        ///
        /// @param[in] p_path Destination INP file; failure to write raises std::ios_base::failure.
        void to_inp(const std::filesystem::path &p_path) const;

    private:
        RecordList m_content;  ///< Ordered source-preserving records owned by this document.
    };
}  // namespace torchfea::inp
