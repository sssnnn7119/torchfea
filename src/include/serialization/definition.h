#pragma once

#include "serialization/archive.h"

#include <algorithm>
#include <deque>
#include <map>
#include <memory>
#include <typeindex>
#include <utility>

namespace torchfea
{
    struct AssemblyDefinition;
    struct BoundaryDefinition;
    struct ConstraintDefinition;
    struct ElementDefinition;
    struct ElementEnergyDefinition;
    struct LoadDefinition;
    struct LoadParameters;
    struct MaterialDefinition;
}

namespace torchfea::archive
{
    /// Associates stable archive tags with the readers and writers of one polymorphic family.
    /// @tparam Base Interface stored by the parent definition.
    template <class Base> class TypeTable
    {
    public:
        /// Registers a concrete type during program startup. The tag is independent of C++ RTTI names.
        /// @tparam T Concrete record with a serialize method.
        /// @param[in] p_tag Unique persistent name within this family.
        /// @param[in] p_read Factory consuming the payload after the type tag.
        /// @return True after successful registration.
        template <class T>
        bool add(const std::string &p_tag, std::shared_ptr<const Base> (*p_read)(Reader &) = &T::deserialize)
        {
            TORCH_CHECK(!p_tag.empty() && p_read, "Invalid archive type: ", p_tag);
            for (const auto &entry : this->m_entries)
            {
                TORCH_CHECK(entry.m_tag != p_tag && entry.m_type != typeid(T), "Duplicate archive type: ", p_tag);
            }
            this->m_entries.push_back({typeid(T), p_tag, p_read, [](Writer &p_out, const Base &p_value)
                                       { static_cast<const T &>(p_value).serialize(p_out); }});
            return true;
        }

        /// Looks up the same concrete name used for model archives and C API queries.
        /// @param[in] p_value Record belonging to this family.
        /// @return Name borrowed from the registry for its lifetime.
        const std::string &get_tag(const Base &p_value) const { return this->_get_entry(p_value).m_tag; }

        /// Writes the registered type name followed by the concrete record.
        /// @param[in,out] p_out Destination archive member.
        /// @param[in] p_value Record belonging to this family.
        void write(Writer &p_out, const Base &p_value) const
        {
            const auto &entry = this->_get_entry(p_value);
            TORCH_CHECK(p_out.m_depth < m_max_depth, "Excessive archive nesting at ", entry.m_tag);
            ++p_out.m_depth;
            try
            {
                p_out.text(entry.m_tag);
                entry.m_write(p_out, p_value);
            }
            catch (...)
            {
                --p_out.m_depth;
                throw;
            }
            --p_out.m_depth;
        }

        /// @param[in,out] p_in Archive member at a type tag.
        /// @return Concrete record with initial inputs on CPU.
        std::shared_ptr<const Base> read(Reader &p_in) const
        {
            const auto tag = p_in.text();
            const auto it = std::ranges::find(this->m_entries, tag, &Entry::m_tag);
            TORCH_CHECK(it != this->m_entries.end(), "Unknown archive type: ", tag);
            TORCH_CHECK(p_in.m_depth < m_max_depth, "Excessive archive nesting at ", tag);
            std::shared_ptr<const Base> value;
            ++p_in.m_depth;
            try
            {
                value = it->m_read(p_in);
            }
            catch (...)
            {
                --p_in.m_depth;
                throw;
            }
            --p_in.m_depth;
            TORCH_CHECK(value, "Empty archive record: ", tag);
            return value;
        }

    private:
        static constexpr size_t m_max_depth = 64; ///< Bound recursive model records on both read and write.

        struct Entry
        {
            std::type_index m_type;                          ///< Concrete C++ type used during encoding.
            std::string m_tag;                               ///< Stable record name.
            std::shared_ptr<const Base> (*m_read)(Reader &); ///< Concrete payload decoder.
            void (*m_write)(Writer &, const Base &);         ///< Concrete payload encoder.
        };

        std::deque<Entry> m_entries; ///< Appending module types keeps borrowed tag strings valid.

        /// Resolves the encoder and public tag together.
        /// @param[in] p_value Concrete record to identify.
        /// @return Matching registration in this family.
        const Entry &_get_entry(const Base &p_value) const
        {
            const auto it = std::ranges::find(this->m_entries, std::type_index(typeid(p_value)), &Entry::m_type);
            TORCH_CHECK(it != this->m_entries.end(), "Unregistered archive type: ", typeid(p_value).name());
            return *it;
        }
    };

    /// Layout and default constructor for one flat work-condition record.
    struct LoadParameterType
    {
        int64_t m_count;                               ///< Number of required entries.
        bool m_optional_length;                        ///< Springs may append their unloaded length.
        std::shared_ptr<LoadParameters> (*m_create)(); ///< Creates the concrete parameter record.

        /// Checks the vector before saving or binding it to a concrete parameter type.
        /// @param[in] p_values Flat work-condition values in Jacobian column order.
        void check(const torch::Tensor &p_values) const;
    };

    /// Persistent type tags for component definitions and work conditions.
    struct Registry
    {
        TypeTable<ElementDefinition> m_elements;                    ///< Mesh blocks.
        TypeTable<MaterialDefinition> m_materials;                  ///< Constitutive laws, including nested laws.
        TypeTable<ElementEnergyDefinition> m_energies;              ///< Independent block energies.
        TypeTable<LoadDefinition> m_loads;                          ///< Load targets.
        std::map<std::type_index, std::string> m_parameter_tags;    ///< Parameter type to stable load tag.
        std::map<std::string, LoadParameterType> m_parameter_types; ///< Flat record layout by load tag.
        TypeTable<ConstraintDefinition> m_constraints;              ///< Kinematic constraints.
        TypeTable<BoundaryDefinition> m_boundaries;                 ///< Prescribed degrees of freedom.

        /// Registers the built-in records of the static kernel.
        Registry();

        /// Registers a load definition and its work-condition record under the same tag.
        /// @tparam T Concrete load model.
        /// @param[in] p_tag Stable type name used in model and result archives.
        /// @param[in] p_count Required entries in the flat vector.
        /// @param[in] p_optional_length Whether an unloaded spring length may follow the required entries.
        template <class T> void add_load(const std::string &p_tag, int64_t p_count, bool p_optional_length = false)
        {
            using Parameters = typename T::Parameters;
            this->m_loads.add<typename T::Definition>(p_tag);
            this->m_parameter_tags.emplace(typeid(Parameters), p_tag);
            this->m_parameter_types.emplace(p_tag, LoadParameterType{p_count, p_optional_length,
                                                                     []() -> std::shared_ptr<LoadParameters>
                                                                     { return std::make_shared<Parameters>(); }});
        }
    };

    /// @return Process-local registry extended by linked modules before the first model is read.
    Registry &registry();

    /// @param[in] p_definition Persistent tree used for the next model build.
    /// @return Encoded topology and initial parameter tensors.
    std::string write_definition(const AssemblyDefinition &p_definition);

    /// @param[in] p_data Encoded model definition member.
    /// @return Editable definition tree without models or device caches.
    AssemblyDefinition read_definition(std::string_view p_data);
} // namespace torchfea::archive
