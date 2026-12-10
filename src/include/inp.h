#pragma once

#include "inp/records.h"

#include <filesystem>
#include <iosfwd>
#include <memory>

namespace torchfea
{
    class FEAController;
}

namespace torchfea::inp
{
    /// Mesh blocks, selections and solid sections in a part or the global mesh.
    struct Parts
    {
        /// Returns zero-based labels and Cartesian coordinates as an [N, 4] tensor.
        ///
        /// @return Rows containing the node label followed by x, y and z.
        torch::Tensor get_nodes() const;
        /// Resolves node labels across repeated or nested node sets.
        ///
        /// @param[in] p_name Node set name.
        /// @return Unique sorted Abaqus labels.
        torch::Tensor node_set_labels(const std::string &p_name) const;
        /// Resolves element labels across repeated or nested element sets.
        ///
        /// @param[in] p_name Element set name.
        /// @return Unique sorted Abaqus labels.
        torch::Tensor element_set_labels(const std::string &p_name) const;

        /// Name for this parts view.
        std::string m_name;
        /// Node blocks for this parts view.
        std::vector<std::shared_ptr<Nodes>> m_node_blocks;
        /// Elements for this parts view.
        std::vector<std::shared_ptr<Elements>> m_elements;
        /// Node sets for this parts view.
        std::vector<std::shared_ptr<NodeSet>> m_node_sets;
        /// Element sets for this parts view.
        std::vector<std::shared_ptr<ElementSet>> m_element_sets;
        /// Surfaces for this parts view.
        std::vector<std::shared_ptr<Surface>> m_surfaces;
        /// Sections for this parts view.
        std::vector<std::shared_ptr<SolidSection>> m_sections;

      private:
        /// Resolves explicit labels, generated ranges and nested set references.
        ///
        /// @param[in] p_name Set name to expand.
        /// @param[in] p_sets Typed set blocks for the part.
        /// @param[in] p_visiting Ancestor set names for cycle detection.
        /// @return Unique sorted Abaqus labels.
        template <class T>
        static torch::Tensor _set_labels(const std::string &p_name,
                                         const std::vector<std::shared_ptr<T>> &p_sets,
                                         const std::vector<std::string> &p_visiting = {});
    };

    /// Material definition and its referenced property records.
    struct Materials
    {
        /// Name for this materials view.
        std::string m_name;
        /// Elastic for this materials view.
        std::shared_ptr<Elastic> m_elastic;
        /// Hyperelastic for this materials view.
        std::shared_ptr<Hyperelastic> m_hyperelastic;
        /// Density for this materials view.
        std::shared_ptr<Density> m_density;
    };

    /// Assembly-level instances, nodes, sets and surfaces.
    struct Assembly
    {
        /// Reads assembly records starting at a specified source line.
        ///
        /// @param[in] p_origin_data Original file lines.
        /// @param[in] p_ind Zero-based first line to read.
        void read(const std::vector<std::string> &p_origin_data, int64_t p_ind);
        /// Writes this assembly to a stream.
        ///
        /// @param[in,out] p_stream Output stream.
        void write_inp(std::ostream &p_stream) const;

        /// Name for this assembly view.
        std::string m_name = "Assembly";
        /// Instances for this assembly view.
        std::vector<std::shared_ptr<Instance>> m_instances;
        /// Node blocks for this assembly view.
        std::vector<std::shared_ptr<Nodes>> m_node_blocks;
        /// Node sets for this assembly view.
        std::vector<std::shared_ptr<NodeSet>> m_node_sets;
        /// Element sets for this assembly view.
        std::vector<std::shared_ptr<ElementSet>> m_element_sets;
        /// Surfaces for this assembly view.
        std::vector<std::shared_ptr<Surface>> m_surfaces;
    };

    /// Analysis step and its ordered keyword records.
    struct Steps
    {
        /// Name for this steps view.
        std::string m_name;
        /// Definition for this steps view.
        std::shared_ptr<StepDefinition> m_definition;
        /// Static for this steps view.
        std::shared_ptr<Static> m_static;
        /// Boundaries for this steps view.
        std::vector<std::shared_ptr<Boundary>> m_boundaries;
        /// Concentrated loads for this steps view.
        std::vector<std::shared_ptr<ConcentratedLoad>> m_concentrated_loads;
        /// Distributed loads for this steps view.
        std::vector<std::shared_ptr<DistributedLoad>> m_distributed_loads;
        /// Surface loads for this steps view.
        std::vector<std::shared_ptr<SurfaceLoad>> m_surface_loads;
        /// Outputs for this steps view.
        std::vector<std::shared_ptr<Output>> m_outputs;
        /// Node outputs for this steps view.
        std::vector<std::shared_ptr<NodeOutput>> m_node_outputs;
        /// Element outputs for this steps view.
        std::vector<std::shared_ptr<ElementOutput>> m_element_outputs;
        /// Other records for this steps view.
        std::vector<std::shared_ptr<InpRecord>> m_other_records;
    };

    /// Abaqus input deck with source-preserving records and shared typed views.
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
        /// @return Abaqus deck with shared, editable keyword views.
        static FeaInp from_controller(const FEAController &p_controller, bool p_nlgeom = true,
                                       double p_initial_increment = .1, double p_minimum_increment = 1e-6,
                                       double p_maximum_increment = .1, int64_t p_maximum_increments = 1000,
                                       bool p_native_interactions = false);
        /// Parses an in-memory input deck.
        ///
        /// @param[in] p_text Input bytes, including original line endings.
        /// @return Parsed model with refreshed views.
        static FeaInp from_text(const std::string &p_text);
        /// Replaces the current records and views by parsing the input.
        ///
        /// @param[in] p_text Input bytes, including original line endings.
        void read_text(const std::string &p_text);
        /// Adds a keyword, comment or data line during incremental model construction.
        ///
        /// @param[in] p_line Input line, including its line terminator.
        void append_line(const std::string &p_line);
        /// Promotes recognized records and rebuilds views referring to the same record objects.
        void refresh_views();
        /// Finds all occurrences of a keyword in input order.
        ///
        /// @param[in] p_keyword Case-insensitive keyword name.
        /// @return Shared handles to matching records.
        std::vector<std::shared_ptr<InpRecord>> find(const std::string &p_keyword) const;
        /// Renders the deck, preserving source bytes of all untouched records.
        ///
        /// @return Complete Abaqus input text including the preamble.
        std::string to_text() const;
        /// Reads a complete deck, preserving undecodable bytes.
        ///
        /// @param[in] p_path Source file.
        void read_inp(const std::filesystem::path &p_path);
        /// Writes the complete rendered deck as bytes.
        ///
        /// @param[in] p_path Destination file.
        void write_inp(const std::filesystem::path &p_path) const;

        /// Views of individual part definitions.
        std::vector<Parts> m_part;
        /// Views of material definitions.
        std::vector<Materials> m_material;
        /// Assembly-level records.
        Assembly m_assemble;
        /// Analysis steps in input order.
        std::vector<Steps> m_steps;
        /// Mesh records outside named parts.
        Parts m_mesh{"Global"};
        /// All keyword records in source order.
        std::vector<std::shared_ptr<InpRecord>> m_records;
        /// Bytes preceding the first keyword, including a byte-order mark if present.
        std::string m_preamble;
        /// Absolute source file path after a successful read.
        std::optional<std::filesystem::path> m_source_path;
    };
} // namespace torchfea::inp
