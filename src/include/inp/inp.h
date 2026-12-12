#pragma once

#include "controller.h"
#include "inp/records.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace torchfea::inp
{
    /// Source-preserving Abaqus document with native model and assembly conversion.
    class FeaInp
    {
    public:
        /// Exports the undeformed model and its registered static work conditions as an Abaqus job.
        ///
        /// @param[in] p_controller Native model, placements, conditions and solver targets to export.
        /// @param[in] p_nlgeom Enables finite-displacement kinematics in exported steps.
        /// @param[in] p_initial_increment Initial load increment for exported static steps.
        /// @param[in] p_minimum_increment Minimum increment for exported static steps.
        /// @param[in] p_maximum_increment Maximum increment for exported static steps.
        /// @param[in] p_maximum_increments Accepted increment limit for exported static steps.
        /// @param[in] p_native_interactions Enables ideal JOIN, HINGE and TRANSLATOR export. Hard contact is always enabled.
        /// @return Owned INP document describing supported model and analysis definitions.
        static FeaInp from_controller(const FEAController &p_controller, bool p_nlgeom = true,
                                      double p_initial_increment = .1, double p_minimum_increment = 1e-6,
                                      double p_maximum_increment = .1, int64_t p_maximum_increments = 1000,
                                      bool p_native_interactions = false);

        /// Reads an Abaqus input deck, preserving unchanged records and unknown keywords.
        ///
        /// @param[in] p_path Source INP file; failure to read raises std::ios_base::failure.
        /// @return Parsed document retaining the original text.
        static FeaInp from_inp(const std::filesystem::path &p_path);

        /// Imports a single part without creating instances or applying assembly conditions.
        ///
        /// @param[in] p_name Exact name of the Abaqus part.
        /// @return Independent definition with mesh, materials, sets and part-local surfaces.
        /// @throws std::out_of_range If the document contains no part with this name.
        std::shared_ptr<PartDefinition> to_part(const std::string &p_name) const;

        /// Imports model geometry, placements, constraints, boundaries and load definitions.
        ///
        /// @param[in] p_create_instance Import the assembly and its conditions if true. False imports only parts.
        /// @return Controller owning the imported model and a default solver without work conditions.
        std::unique_ptr<FEAController> to_controller(bool p_create_instance = true) const;

        /// Writes the document, preserving the source text of unchanged records.
        ///
        /// @param[in] p_path Destination INP file; failure to write raises std::ios_base::failure.
        void to_inp(const std::filesystem::path &p_path) const;

    private:
        RecordList m_content;  ///< Ordered source-preserving records owned by this document.

        /// Takes ownership of parsed or exported document records.
        ///
        /// @param[in] p_content Ordered keyword records transferred into this document.
        explicit FeaInp(RecordList p_content);
    };
}  // namespace torchfea::inp
