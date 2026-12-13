#pragma once

#include <torch/types.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace torchfea::inp
{
    /// Base of editable Abaqus keyword records, retaining the original spelling until an edit.
    class InpRecord
    {
    public:
        /// Releases this record through its polymorphic interface.
        virtual ~InpRecord() = default;

        /// Returns the uppercase Abaqus keyword.
        ///
        /// @return Keyword without a leading asterisk.
        virtual std::string_view get_keyword() const = 0;

        /// Returns parameter names rendered from typed fields.
        ///
        /// @return Recognized option names with static storage duration.
        virtual std::span<const std::string_view> get_known_parameters() const
        {
            return {};
        }

        /// Returns typed header parameters in output order, including valueless flags.
        ///
        /// @return Option names and optional values in declaration order.
        virtual std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const
        {
            return {};
        }

        /// Returns formatted data lines without line terminators.
        ///
        /// @return Formatted rows belonging to this keyword.
        virtual std::vector<std::string> get_data_lines() const
        {
            return {};
        }

        /// Captures input bytes and the original canonical rendering.
        ///
        /// @param[in] p_header Source header including continuation lines.
        /// @param[in] p_data Source data and comment lines including terminators.
        void bind_source(const std::string &p_header, const std::vector<std::string> &p_data);

        /// Returns the original bytes for an unchanged record or renders edited fields.
        ///
        /// @return Complete header and data lines.
        virtual std::string to_text() const;

    private:
        /// Original header including line endings.
        std::string m_source_header;

        /// Original data and comment lines.
        std::vector<std::string> m_source_data;

        /// Canonical text captured when parsing the record.
        std::string m_original_render;

        /// Formats typed fields with the source newline convention and unknown options.
        ///
        /// @return Canonical header and data lines for the current field values.
        std::string _render() const;
    };

    /// An ordered sequence owning each of its keyword records.
    class RecordList
    {
    public:
        /// Exclusive ownership permits inserting, removing and moving complete blocks.
        std::vector<std::unique_ptr<InpRecord>> m_records;

        /// Constructs a keyword at the end of this sequence.
        ///
        /// @tparam T Concrete record type.
        /// @tparam Args Constructor argument types forwarded to the new record.
        /// @param[in] p_args Arguments forwarded to its constructor.
        /// @return The inserted record, valid until it is removed from the document.
        template <class T, class... Args>
        T &emplace(Args &&...p_args)
        {
            auto record = std::make_unique<T>(std::forward<Args>(p_args)...);
            T &inserted = *record;
            this->m_records.push_back(std::move(record));
            return inserted;
        }

        /// Selects immediate children of the requested C++ type, in input order.
        ///
        /// @tparam T Record type to select.
        /// @return Borrowed pointers valid while the selected records remain in the document.
        template <class T>
        std::vector<T *> select()
        {
            return this->select_records<T>();
        }

        /// Selects read-only immediate children of the requested C++ type.
        ///
        /// @tparam T Record type to select.
        /// @return Borrowed pointers in input order.
        template <class T>
        std::vector<const T *> select() const
        {
            return this->select_records<const T>();
        }

        /// Serializes records in document order, preserving original text for unchanged records.
        ///
        /// @return Concatenated record text in source order.
        std::string to_text() const;

    private:
        /// Selects matching immediate children while retaining the requested const qualification.
        ///
        /// @tparam T Mutable or read-only record type to select.
        /// @return Borrowed matching records in document order.
        template <class T>
        std::vector<T *> select_records() const
        {
            std::vector<T *> result;
            for (const auto &record : this->m_records)
            {
                if (auto *value = dynamic_cast<T *>(record.get()))
                {
                    result.push_back(value);
                }
            }
            return result;
        }
    };

    /// RawRecord keyword record.
    class RawRecord : public InpRecord
    {
    public:
        /// Uppercase keyword name.
        std::string m_keyword_name;

        /// Original keyword and data lines including terminators.
        std::string m_text;

        /// Preserves the source text of an unparsed keyword or comment for a later write.
        ///
        /// @param[in] p_keyword_name Uppercase keyword name.
        /// @param[in] p_text Original keyword and data lines including terminators.
        explicit RawRecord(std::string p_keyword_name = "", std::string p_text = "")
            : m_keyword_name(std::move(p_keyword_name)), m_text(std::move(p_text))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return this->m_keyword_name;
        }

        /// Returns the source bytes verbatim.
        ///
        /// @return Original text including line endings.
        std::string to_text() const override;
    };

    /// Nodes keyword record.
    class Nodes : public InpRecord
    {
    public:
        /// Original Abaqus labels in record order.
        torch::Tensor m_labels;

        /// Cartesian node coordinates in record order.
        torch::Tensor m_coordinates;

        /// Node set for this record.
        std::optional<std::string> m_node_set;

        /// Pairs each Abaqus node label with its coordinate row and optional node set.
        ///
        /// @param[in] p_labels Original Abaqus labels in record order.
        /// @param[in] p_coordinates Cartesian node coordinates in record order.
        /// @param[in] p_node_set Node set for this record.
        explicit Nodes(torch::Tensor p_labels = torch::empty({0}, torch::kLong),
                       torch::Tensor p_coordinates = torch::empty({0, 3}, torch::kDouble),
                       std::optional<std::string> p_node_set = {})
            : m_labels(p_labels.cpu()), m_coordinates(p_coordinates.cpu()),
              m_node_set(std::move(p_node_set))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "NODE";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"nset"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Elements keyword record.
    class Elements : public InpRecord
    {
    public:
        /// Element type for this record.
        std::string m_element_type;

        /// Original Abaqus labels in record order.
        torch::Tensor m_labels;

        /// Original Abaqus node labels for each element.
        torch::Tensor m_connectivity;

        /// Element set for this record.
        std::optional<std::string> m_element_set;

        /// Instance qualifier for a SPRING1 endpoint outside the assembly node table.
        std::optional<std::string> m_node_instance;

        /// Stores the element type, original labels and connectivity of one element block.
        ///
        /// @param[in] p_element_type Element type for this record.
        /// @param[in] p_labels Original Abaqus labels in record order.
        /// @param[in] p_connectivity Original Abaqus node labels for each element.
        /// @param[in] p_element_set Element set for this record.
        explicit Elements(std::string p_element_type = "C3D4",
                          torch::Tensor p_labels = torch::empty({0}, torch::kLong),
                          torch::Tensor p_connectivity = torch::empty({0, 4}, torch::kLong),
                          std::optional<std::string> p_element_set = {})
            : m_element_type(std::move(p_element_type)), m_labels(p_labels.cpu()),
              m_connectivity(p_connectivity.cpu()), m_element_set(std::move(p_element_set))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "ELEMENT";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"type", "elset"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Shared member syntax for Abaqus node and element sets.
    class LabelSet : public InpRecord
    {
    public:
        /// Name in the Abaqus keyword header.
        std::string m_name;

        /// Set members as labels or nested set names.
        std::vector<std::string> m_members;

        /// Interpret members as start, end and stride triples.
        bool m_generate;

        /// Instance for this record.
        std::optional<std::string> m_instance;

        /// Records explicit labels, nested set references or generated ranges under one name.
        ///
        /// @param[in] p_name Name in the Abaqus keyword header.
        /// @param[in] p_members Set members as labels or nested set names.
        /// @param[in] p_generate Interpret members as start, end and stride triples.
        /// @param[in] p_instance Instance for this record.
        explicit LabelSet(std::string p_name = "", std::vector<std::string> p_members = {},
                          bool p_generate = false, std::optional<std::string> p_instance = {})
            : m_name(std::move(p_name)), m_members(std::move(p_members)), m_generate(p_generate),
              m_instance(std::move(p_instance))
        {
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;

        /// Returns unique sorted set labels, expanding generated ranges.
        ///
        /// @return Sorted integer tensor of set members.
        torch::Tensor get_numeric_labels() const;
    };

    /// Abaqus node labels and nested node sets.
    class NodeSet : public LabelSet
    {
    public:
        using LabelSet::LabelSet;

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "NSET";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"nset", "generate", "instance"};
            return names;
        }
    };

    /// ElementSet keyword record.
    class ElementSet : public LabelSet
    {
    public:
        /// Collects element labels using the set syntax shared with node sets.
        using LabelSet::LabelSet;

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "ELSET";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"elset", "generate", "instance"};
            return names;
        }
    };

    /// SurfaceEntry entry in an Abaqus data row.
    struct SurfaceEntry
    {
        /// Label or set name targeted by the entry.
        std::string m_target{};

        /// Face for this record.
        std::string m_face = "";

        /// Weight for this record.
        std::optional<double> m_weight = {};
    };

    /// Surface keyword record.
    class Surface : public InpRecord
    {
    public:
        /// Name in the Abaqus keyword header.
        std::string m_name;

        /// Surface type for this record.
        std::string m_surface_type;

        /// Surface targets in source order.
        std::vector<SurfaceEntry> m_entries;

        /// Groups face or node selections under a surface name for loads and interactions.
        ///
        /// @param[in] p_name Name in the Abaqus keyword header.
        /// @param[in] p_surface_type Surface type for this record.
        /// @param[in] p_entries Surface targets in source order.
        explicit Surface(std::string p_name = "", std::string p_surface_type = "ELEMENT",
                         std::vector<SurfaceEntry> p_entries = {})
            : m_name(std::move(p_name)), m_surface_type(std::move(p_surface_type)),
              m_entries(std::move(p_entries))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "SURFACE";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"name", "type"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// SolidSection keyword record.
    class SolidSection : public InpRecord
    {
    public:
        /// Element set for this record.
        std::string m_element_set;

        /// Material for this record.
        std::string m_material;

        /// Thickness for this record.
        std::optional<double> m_thickness;

        /// Assigns a material to a set of solid elements.
        ///
        /// @param[in] p_element_set Element set for this record.
        /// @param[in] p_material Material for this record.
        /// @param[in] p_thickness Thickness for this record.
        explicit SolidSection(std::string p_element_set = "", std::string p_material = "",
                              std::optional<double> p_thickness = {})
            : m_element_set(std::move(p_element_set)), m_material(std::move(p_material)),
              m_thickness(std::move(p_thickness))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "SOLID SECTION";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"elset", "material"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// NamedRecord keyword record.
    class NamedRecord : public InpRecord
    {
    public:
        /// Name in the Abaqus keyword header.
        std::string m_name;

        /// Stores the name used to reference this keyword from other records.
        ///
        /// @param[in] p_name Name in the Abaqus keyword header.
        explicit NamedRecord(std::string p_name = "") : m_name(std::move(p_name))
        {
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"name"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;
    };

    /// A named opening keyword, its ordered children and its optional closing keyword.
    class NamedBlock : public NamedRecord
    {
    public:
        /// Records between this block's opening and closing keywords.
        RecordList m_content;

        /// Original closing keyword including its trailing comments. Materials close implicitly.
        std::unique_ptr<InpRecord> m_end;

        /// Groups a named keyword with its nested records and optional closing keyword.
        ///
        /// @param[in] p_name Block name.
        /// @param[in] p_end_name Closing keyword suffix, or empty for an implicitly closed block.
        explicit NamedBlock(std::string p_name, std::string_view p_end_name = {});

        /// Serializes the block header, child records and closing keyword when present.
        ///
        /// @return Opening keyword, child records and original closing record when present.
        std::string to_text() const override;
    };

    /// Part keyword record.
    class Part : public NamedBlock
    {
    public:
        /// Groups mesh, sets, surfaces and section assignments under a named Abaqus part.
        ///
        /// @param[in] p_name Name in the opening keyword.
        explicit Part(std::string p_name = "") : NamedBlock(std::move(p_name), "Part")
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "PART";
        }
    };

    /// Material keyword record.
    class Material : public NamedBlock
    {
    public:
        /// Groups constitutive properties under a material name.
        using NamedBlock::NamedBlock;

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "MATERIAL";
        }
    };

    /// Assembly keyword record.
    class Assembly : public NamedBlock
    {
    public:
        /// Creates the named assembly block that groups placements, reference nodes and constraints.
        ///
        /// @param[in] p_name Name in the opening keyword.
        explicit Assembly(std::string p_name = "") : NamedBlock(std::move(p_name), "Assembly")
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "ASSEMBLY";
        }
    };

    /// Step keyword record.
    class Step : public NamedBlock
    {
    public:
        /// Enable geometric nonlinearity.
        bool m_nlgeom;

        /// Maximum number of increments for the step.
        int64_t m_maximum_increments;

        /// Opens an analysis step with its geometric nonlinearity and increment controls.
        ///
        /// @param[in] p_name Name in the Abaqus keyword header.
        /// @param[in] p_nlgeom Enable geometric nonlinearity.
        /// @param[in] p_maximum_increments Maximum number of increments for the step.
        explicit Step(std::string p_name = "", bool p_nlgeom = false, int64_t p_maximum_increments = 100)
            : NamedBlock(std::move(p_name), "Step"), m_nlgeom(p_nlgeom),
              m_maximum_increments(p_maximum_increments)
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "STEP";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"name", "nlgeom", "inc"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;
    };

    /// Elastic keyword record.
    class Elastic : public InpRecord
    {
    public:
        /// Young modulus for this record.
        double m_young_modulus;

        /// Poisson ratio for this record.
        double m_poisson_ratio;

        /// Records the constants of a linear elastic material.
        ///
        /// @param[in] p_young_modulus Young modulus for this record.
        /// @param[in] p_poisson_ratio Poisson ratio for this record.
        explicit Elastic(double p_young_modulus = 1.0, double p_poisson_ratio = 0.3)
            : m_young_modulus(p_young_modulus), m_poisson_ratio(p_poisson_ratio)
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "ELASTIC";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Hyperelastic keyword record.
    class Hyperelastic : public InpRecord
    {
    public:
        /// Model for this record.
        std::string m_model;

        /// Order for this record.
        int64_t m_order;

        /// Material constants in Abaqus order.
        std::vector<double> m_constants;

        /// Records a hyperelastic law and the coefficients used to define it.
        ///
        /// @param[in] p_model Model for this record.
        /// @param[in] p_order Order for this record.
        /// @param[in] p_constants Material constants in Abaqus order.
        explicit Hyperelastic(std::string p_model = "NEO HOOKE", int64_t p_order = 1,
                              std::vector<double> p_constants = {})
            : m_model(std::move(p_model)), m_order(p_order), m_constants(std::move(p_constants))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "HYPERELASTIC";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{
                "neo hooke",  "mooney-rivlin",      "yeoh", "ogden", "arruda-boyce",
                "polynomial", "reduced polynomial", "n", "user", "type", "properties"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Density keyword record.
    class Density : public InpRecord
    {
    public:
        /// Value for this record.
        double m_value;

        /// Records the mass density of the current material.
        ///
        /// @param[in] p_value Value for this record.
        explicit Density(double p_value = 0.0) : m_value(p_value)
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "DENSITY";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Instance keyword record.
    class Instance : public NamedBlock
    {
    public:
        /// Part name for this record.
        std::string m_part_name;

        /// Instance translation before axis rotation.
        std::optional<std::array<double, 3>> m_translation;

        /// Two points on the rotation axis followed by the angle in degrees.
        std::optional<std::array<double, 7>> m_rotation;

        /// Places a named copy of a part in the assembly using the supplied translation and rotation.
        ///
        /// @param[in] p_name Name in the Abaqus keyword header.
        /// @param[in] p_part_name Part name for this record.
        /// @param[in] p_translation Instance translation before axis rotation.
        /// @param[in] p_rotation Two points on the rotation axis followed by the angle in degrees.
        explicit Instance(std::string p_name = "", std::string p_part_name = "",
                          std::optional<std::array<double, 3>> p_translation = {},
                          std::optional<std::array<double, 7>> p_rotation = {})
            : NamedBlock(std::move(p_name), "Instance"), m_part_name(std::move(p_part_name)),
              m_translation(std::move(p_translation)), m_rotation(std::move(p_rotation))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "INSTANCE";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"name", "part"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;

        /// Combines the instance translation and rotation into a homogeneous placement transform.
        ///
        /// @return Independent CPU float64 matrix [4,4] mapping part coordinates to assembly coordinates.
        torch::Tensor get_transform_matrix() const;
    };

    /// Static keyword record.
    class Static : public InpRecord
    {
    public:
        /// Initial increment for this record.
        double m_initial_increment;

        /// Time period for this record.
        double m_time_period;

        /// Minimum increment for this record.
        std::optional<double> m_minimum_increment;

        /// Maximum increment for this record.
        std::optional<double> m_maximum_increment;

        /// Specifies the step duration and increment limits for a static analysis.
        ///
        /// @param[in] p_initial_increment Initial increment for this record.
        /// @param[in] p_time_period Time period for this record.
        /// @param[in] p_minimum_increment Minimum increment for this record.
        /// @param[in] p_maximum_increment Maximum increment for this record.
        explicit Static(double p_initial_increment = 0.1, double p_time_period = 1.0,
                        std::optional<double> p_minimum_increment = {},
                        std::optional<double> p_maximum_increment = {})
            : m_initial_increment(p_initial_increment), m_time_period(p_time_period),
              m_minimum_increment(std::move(p_minimum_increment)),
              m_maximum_increment(std::move(p_maximum_increment))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "STATIC";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// BoundaryValue entry in an Abaqus data row.
    struct BoundaryValue
    {
        /// Label or set name targeted by the entry.
        std::string m_target{};

        /// First dof for this record.
        int64_t m_first_dof{};

        /// Last dof for this record.
        int64_t m_last_dof{};

        /// Value for this record.
        double m_value = 0.0;
    };

    /// Boundary keyword record.
    class Boundary : public InpRecord
    {
    public:
        /// Data entries in source order.
        std::vector<BoundaryValue> m_values;

        /// Groups prescribed nodal components and their values into a boundary condition block.
        ///
        /// @param[in] p_values Data entries in source order.
        explicit Boundary(std::vector<BoundaryValue> p_values = {}) : m_values(std::move(p_values))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "BOUNDARY";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// NodalForce entry in an Abaqus data row.
    struct NodalForce
    {
        /// Label or set name targeted by the entry.
        std::string m_target{};

        /// Dof for this record.
        int64_t m_dof{};

        /// Magnitude for this record.
        double m_magnitude{};
    };

    /// ConcentratedLoad keyword record.
    class ConcentratedLoad : public InpRecord
    {
    public:
        /// Data entries in source order.
        std::vector<NodalForce> m_values;

        /// Associates force or moment values with individual nodal components.
        ///
        /// @param[in] p_values Data entries in source order.
        explicit ConcentratedLoad(std::vector<NodalForce> p_values = {}) : m_values(std::move(p_values))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "CLOAD";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// DistributedForce entry in an Abaqus data row.
    struct DistributedForce
    {
        /// Label or set name targeted by the entry.
        std::string m_target{};

        /// Load type for this record.
        std::string m_load_type{};

        /// Magnitude for this record.
        double m_magnitude{};
    };

    /// DistributedLoad keyword record.
    class DistributedLoad : public InpRecord
    {
    public:
        /// Data entries in source order.
        std::vector<DistributedForce> m_values;

        /// Groups distributed load entries by their element or set targets.
        ///
        /// @param[in] p_values Data entries in source order.
        explicit DistributedLoad(std::vector<DistributedForce> p_values = {}) : m_values(std::move(p_values))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "DLOAD";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// SurfaceLoad keyword record.
    class SurfaceLoad : public DistributedLoad
    {
    public:
        /// Uses the distributed load fields to prescribe a load on a named surface.
        using DistributedLoad::DistributedLoad;

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "DSLOAD";
        }
    };

    /// Coupling keyword record.
    class Coupling : public InpRecord
    {
    public:
        /// Name in the Abaqus keyword header.
        std::string m_name;

        /// Reference node for this record.
        std::string m_reference_node;

        /// Surface for this record.
        std::string m_surface;

        /// Associates a reference point with the surface controlled by the coupling.
        ///
        /// @param[in] p_name Name in the Abaqus keyword header.
        /// @param[in] p_reference_node Reference node for this record.
        /// @param[in] p_surface Surface for this record.
        explicit Coupling(std::string p_name = "", std::string p_reference_node = "",
                          std::string p_surface = "")
            : m_name(std::move(p_name)), m_reference_node(std::move(p_reference_node)),
              m_surface(std::move(p_surface))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "COUPLING";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"constraint name", "ref node", "surface"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;
    };

    /// Kinematic keyword record.
    class Kinematic : public InpRecord
    {
    public:
        /// First dof for this record.
        int64_t m_first_dof;

        /// Last dof for this record.
        int64_t m_last_dof;

        /// Selects the components that follow the coupling reference point.
        ///
        /// @param[in] p_first_dof First dof for this record.
        /// @param[in] p_last_dof Last dof for this record.
        explicit Kinematic(int64_t p_first_dof = 1, int64_t p_last_dof = 3)
            : m_first_dof(p_first_dof), m_last_dof(p_last_dof)
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "KINEMATIC";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Spring keyword record.
    class Spring : public InpRecord
    {
    public:
        /// Element set for this record.
        std::string m_element_set;

        /// Stiffness for this record.
        double m_stiffness;

        /// First dof for this record.
        std::optional<int64_t> m_first_dof;

        /// Second dof for this record.
        std::optional<int64_t> m_second_dof;

        /// Assigns a linear stiffness and any selected endpoint components to a spring element set.
        ///
        /// @param[in] p_element_set Element set for this record.
        /// @param[in] p_stiffness Stiffness for this record.
        /// @param[in] p_first_dof First dof for this record.
        /// @param[in] p_second_dof Second dof for this record.
        explicit Spring(std::string p_element_set = "", double p_stiffness = 1.0,
                        std::optional<int64_t> p_first_dof = {}, std::optional<int64_t> p_second_dof = {})
            : m_element_set(std::move(p_element_set)), m_stiffness(p_stiffness),
              m_first_dof(std::move(p_first_dof)), m_second_dof(std::move(p_second_dof))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "SPRING";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"elset"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// ConnectorSection keyword record.
    class ConnectorSection : public InpRecord
    {
    public:
        /// Element set for this record.
        std::string m_element_set;

        /// Connection type for this record.
        std::string m_connection_type;

        /// First orientation for this record.
        std::optional<std::string> m_first_orientation;

        /// Second orientation for this record.
        std::optional<std::string> m_second_orientation;

        /// Selects the connector motion and optional local axes for an element set.
        ///
        /// @param[in] p_element_set Element set for this record.
        /// @param[in] p_connection_type Connection type for this record.
        /// @param[in] p_first_orientation First orientation for this record.
        /// @param[in] p_second_orientation Second orientation for this record.
        explicit ConnectorSection(std::string p_element_set = "", std::string p_connection_type = "JOIN",
                                  std::optional<std::string> p_first_orientation = {},
                                  std::optional<std::string> p_second_orientation = {})
            : m_element_set(std::move(p_element_set)), m_connection_type(std::move(p_connection_type)),
              m_first_orientation(std::move(p_first_orientation)),
              m_second_orientation(std::move(p_second_orientation))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "CONNECTOR SECTION";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"elset"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Orientation keyword record.
    class Orientation : public InpRecord
    {
    public:
        /// Name in the Abaqus keyword header.
        std::string m_name;

        /// First axis for this record.
        std::array<double, 3> m_first_axis;

        /// Second axis for this record.
        std::array<double, 3> m_second_axis;

        /// Rotation axis for this record.
        int64_t m_rotation_axis;

        /// Additional angle for this record.
        double m_additional_angle;

        /// Defines a local frame from two directions and an optional additional rotation.
        ///
        /// @param[in] p_name Name in the Abaqus keyword header.
        /// @param[in] p_first_axis First axis for this record.
        /// @param[in] p_second_axis Second axis for this record.
        /// @param[in] p_rotation_axis Rotation axis for this record.
        /// @param[in] p_additional_angle Additional angle for this record.
        explicit Orientation(std::string p_name = "", std::array<double, 3> p_first_axis = {1.0, 0.0, 0.0},
                             std::array<double, 3> p_second_axis = {0.0, 1.0, 0.0},
                             int64_t p_rotation_axis = 1, double p_additional_angle = 0.0)
            : m_name(std::move(p_name)), m_first_axis(std::move(p_first_axis)),
              m_second_axis(std::move(p_second_axis)), m_rotation_axis(p_rotation_axis),
              m_additional_angle(p_additional_angle)
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "ORIENTATION";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"name", "system"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// MpcValue entry in an Abaqus data row.
    struct MpcValue
    {
        /// Constraint type for this record.
        std::string m_constraint_type{};

        /// Nodes for this record.
        std::vector<std::string> m_nodes{};
    };

    /// MultiPointConstraint keyword record.
    class MultiPointConstraint : public InpRecord
    {
    public:
        /// Data entries in source order.
        std::vector<MpcValue> m_values;

        /// Groups dependent and driving nodes by their multipoint constraint type.
        ///
        /// @param[in] p_values Data entries in source order.
        explicit MultiPointConstraint(std::vector<MpcValue> p_values = {}) : m_values(std::move(p_values))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "MPC";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// Output keyword record.
    class Output : public InpRecord
    {
    public:
        /// Output type for this record.
        std::string m_output_type;

        /// Frequency for this record.
        std::optional<int64_t> m_frequency;

        /// Selects the output mode for the following variable requests.
        ///
        /// @param[in] p_output_type Output type for this record.
        /// @param[in] p_frequency Frequency for this record.
        explicit Output(std::string p_output_type = "FIELD", std::optional<int64_t> p_frequency = {})
            : m_output_type(std::move(p_output_type)), m_frequency(std::move(p_frequency))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "OUTPUT";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"field", "history", "frequency"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;
    };

    /// NodeOutput keyword record.
    class NodeOutput : public InpRecord
    {
    public:
        /// Requested output variables in file order.
        std::vector<std::string> m_variables;

        /// Node set for this record.
        std::optional<std::string> m_node_set;

        /// Requests nodal variables, optionally restricted to a named node set.
        ///
        /// @param[in] p_variables Requested output variables in file order.
        /// @param[in] p_node_set Node set for this record.
        explicit NodeOutput(std::vector<std::string> p_variables = {"U", "RF"},
                            std::optional<std::string> p_node_set = {})
            : m_variables(std::move(p_variables)), m_node_set(std::move(p_node_set))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "NODE OUTPUT";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"nset"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// ElementOutput keyword record.
    class ElementOutput : public InpRecord
    {
    public:
        /// Requested output variables in file order.
        std::vector<std::string> m_variables;

        /// Element set for this record.
        std::optional<std::string> m_element_set;

        /// Requests element variables, optionally restricted to a named element set.
        ///
        /// @param[in] p_variables Requested output variables in file order.
        /// @param[in] p_element_set Element set for this record.
        explicit ElementOutput(std::vector<std::string> p_variables = {"S", "E"},
                               std::optional<std::string> p_element_set = {})
            : m_variables(std::move(p_variables)), m_element_set(std::move(p_element_set))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "ELEMENT OUTPUT";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"elset"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// SurfaceInteraction keyword record.
    class SurfaceInteraction : public NamedRecord
    {
    public:
        /// Names a contact property that can be assigned to one or more surface pairs.
        using NamedRecord::NamedRecord;

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "SURFACE INTERACTION";
        }
    };

    /// SurfaceBehavior keyword record.
    class SurfaceBehavior : public InpRecord
    {
    public:
        /// Pressure overclosure for this record.
        std::string m_pressure_overclosure;

        /// Specifies the normal pressure law for the active surface interaction.
        ///
        /// @param[in] p_pressure_overclosure Pressure overclosure for this record.
        explicit SurfaceBehavior(std::string p_pressure_overclosure = "HARD")
            : m_pressure_overclosure(std::move(p_pressure_overclosure))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "SURFACE BEHAVIOR";
        }

        /// Returns the header options represented by typed fields.
        ///
        /// @return Recognized parameter names used when merging source options.
        std::span<const std::string_view> get_known_parameters() const override
        {
            /// Header options represented by this record's typed fields.
            static constexpr std::string_view names[]{"pressure-overclosure"};
            return names;
        }

        /// Returns keyword options in Abaqus output order.
        ///
        /// @return Parameter names and optional values. A missing value denotes a flag.
        std::vector<std::pair<std::string, std::optional<std::string>>> get_header_values() const override;
    };

    /// GeneralContact keyword record.
    class GeneralContact : public InpRecord
    {
    public:
        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "CONTACT";
        }
    };

    /// ContactPair entry in an Abaqus data row.
    struct ContactPair
    {
        /// First surface for this record.
        std::string m_first_surface{};

        /// Second surface for this record.
        std::string m_second_surface{};
    };

    /// ContactInclusions keyword record.
    class ContactInclusions : public InpRecord
    {
    public:
        /// Included contact surface pairs.
        std::vector<ContactPair> m_pairs;

        /// Selects the surface pairs included in general contact.
        ///
        /// @param[in] p_pairs Included contact surface pairs.
        explicit ContactInclusions(std::vector<ContactPair> p_pairs = {}) : m_pairs(std::move(p_pairs))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "CONTACT INCLUSIONS";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };

    /// ContactProperty entry in an Abaqus data row.
    struct ContactProperty
    {
        /// First surface for this record.
        std::string m_first_surface{};

        /// Second surface for this record.
        std::string m_second_surface{};

        /// Interaction for this record.
        std::string m_interaction{};
    };

    /// ContactPropertyAssignment keyword record.
    class ContactPropertyAssignment : public InpRecord
    {
    public:
        /// Interaction property assignments in source order.
        std::vector<ContactProperty> m_assignments;

        /// Assigns named interaction properties to the selected contact pairs.
        ///
        /// @param[in] p_assignments Interaction property assignments in source order.
        explicit ContactPropertyAssignment(std::vector<ContactProperty> p_assignments = {})
            : m_assignments(std::move(p_assignments))
        {
        }

        /// Returns the keyword used in this record header.
        ///
        /// @return Abaqus keyword without a leading asterisk.
        std::string_view get_keyword() const override
        {
            return "CONTACT PROPERTY ASSIGNMENT";
        }

        /// Formats data entries in Abaqus output order.
        ///
        /// @return One string per data line, without line terminators.
        std::vector<std::string> get_data_lines() const override;
    };
}  // namespace torchfea::inp
