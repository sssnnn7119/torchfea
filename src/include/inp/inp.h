#pragma once

#include "inp/records.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace torchfea
{
    class FEAController;
}

namespace torchfea::inp
{
    /// Abaqus input deck with source-preserving records and nested keyword blocks.
    class FeaInp
    {
      public:
        /// Creates an editable Abaqus static job from the undeformed assembly.
        ///
        /// @param[in] p_controller Native model to convert.
        /// @param[in] p_nlgeom Enable geometric nonlinearity in the Abaqus step.
        /// @param[in] p_initial_increment Initial load increment.
        /// @param[in] p_minimum_increment Smallest permitted load increment.
        /// @param[in] p_maximum_increment Largest permitted load increment.
        /// @param[in] p_maximum_increments Maximum increments in the static step.
        /// @param[in] p_native_interactions Allow ideal connector representations for penalty joints.
        /// @return Abaqus deck with editable keyword blocks.
        static FeaInp from_controller(const FEAController &p_controller, bool p_nlgeom = true,
                                       double p_initial_increment = .1, double p_minimum_increment = 1e-6,
                                       double p_maximum_increment = .1, int64_t p_maximum_increments = 1000,
                                       bool p_native_interactions = false);
        /// Reads an Abaqus input file, preserving its original bytes.
        ///
        /// @param[in] p_path Source INP file.
        /// @return Parsed INP model.
        static FeaInp from_inp(const std::filesystem::path &p_path);
        /// Imports solid parts, material assignments, named sets and surfaces into a controller.
        ///
        /// @param[in] p_create_instance Create one identity-transform instance for each imported part.
        /// @return Controller owning the imported assembly.
        std::shared_ptr<FEAController> to_controller(bool p_create_instance = true) const;
        /// Writes this model as an Abaqus input file.
        ///
        /// @param[in] p_path Destination INP file.
        void to_inp(const std::filesystem::path &p_path) const;

      private:
        /// Top-level records, including the source preamble, in input order.
        RecordList m_content;

        /// @param[in] p_content Parsed or exported Abaqus records.
        explicit FeaInp(RecordList p_content);
    };
} // namespace torchfea::inp
