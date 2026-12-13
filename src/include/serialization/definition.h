#pragma once

#include "serialization/archive.h"

#include <c10/util/ScopeExit.h>

#include <algorithm>
#include <memory>
#include <typeindex>
#include <utility>
#include <vector>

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
    template <class Base>
    class TypeTable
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
            this->_add({typeid(T), p_tag, p_read, [](Writer &p_out, const Base &p_value)
            {
                static_cast<const T &>(p_value).serialize(p_out);
            }});
            return true;
        }

        /// Writes the registered type name followed by the concrete record.
        /// @param[in,out] p_out Destination archive member.
        /// @param[in] p_value Record belonging to this family.
        void write(Writer &p_out, const Base &p_value) const
        {
            const auto it = std::find_if(this->m_entries.begin(), this->m_entries.end(),
                                         [&](const Entry &p_entry) { return p_entry.m_type == typeid(p_value); });
            TORCH_CHECK(it != this->m_entries.end(), "Unregistered archive type: ", typeid(p_value).name());
            TORCH_CHECK(p_out.m_depth < m_max_depth, "Excessive archive nesting at ", it->m_tag);
            ++p_out.m_depth;
            const auto restore = c10::make_scope_exit([&] { --p_out.m_depth; });
            p_out.text(it->m_tag);
            it->m_write(p_out, p_value);
        }

        /// @param[in,out] p_in Archive member at a type tag.
        /// @return Concrete record with initial inputs on CPU.
        std::shared_ptr<const Base> read(Reader &p_in) const
        {
            const auto tag = p_in.text();
            const auto it = std::find_if(this->m_entries.begin(), this->m_entries.end(),
                                         [&](const Entry &p_entry) { return p_entry.m_tag == tag; });
            TORCH_CHECK(it != this->m_entries.end(), "Unknown archive type: ", tag);
            TORCH_CHECK(p_in.m_depth < m_max_depth, "Excessive archive nesting at ", tag);
            ++p_in.m_depth;
            const auto restore = c10::make_scope_exit([&] { --p_in.m_depth; });
            auto value = it->m_read(p_in);
            TORCH_CHECK(value, "Empty archive record: ", tag);
            return value;
        }

    private:
        static constexpr size_t m_max_depth = 64; ///< Bound recursive model records on both read and write.

        struct Entry
        {
            std::type_index m_type; ///< Concrete C++ type used during encoding.
            std::string m_tag; ///< Stable record name.
            std::shared_ptr<const Base> (*m_read)(Reader &); ///< Concrete payload decoder.
            void (*m_write)(Writer &, const Base &); ///< Concrete payload encoder.
        };

        std::vector<Entry> m_entries; ///< One reader and writer per registered type.

        /// Registers both directions together and rejects duplicate types or tags.
        /// @param[in] p_entry Complete record for one concrete type.
        void _add(Entry p_entry)
        {
            TORCH_CHECK(!p_entry.m_tag.empty() && p_entry.m_read, "Invalid archive type: ", p_entry.m_tag);
            for (const auto &entry : this->m_entries)
            {
                TORCH_CHECK(entry.m_tag != p_entry.m_tag && entry.m_type != p_entry.m_type,
                            "Duplicate archive type: ", p_entry.m_tag);
            }
            this->m_entries.push_back(std::move(p_entry));
        }
    };

    /// Separate tag spaces allow a load and its work-condition inputs to share one name.
    struct Registry
    {
        TypeTable<ElementDefinition> m_elements; ///< Mesh blocks.
        TypeTable<MaterialDefinition> m_materials; ///< Constitutive laws, including nested laws.
        TypeTable<ElementEnergyDefinition> m_energies; ///< Independent block energies.
        TypeTable<LoadDefinition> m_loads; ///< Load targets.
        TypeTable<LoadParameters> m_parameters; ///< Work-condition values.
        TypeTable<ConstraintDefinition> m_constraints; ///< Kinematic constraints.
        TypeTable<BoundaryDefinition> m_boundaries; ///< Prescribed degrees of freedom.

        /// Registers the built-in records of the static kernel.
        Registry();
    };

    /// @return Process-local registry extended by linked modules before the first model is read.
    Registry &registry();

    /// @param[in] p_definition Persistent tree used for the next model build.
    /// @return Encoded topology and initial parameter tensors.
    std::string write_definition(const AssemblyDefinition &p_definition);

    /// @param[in] p_data Encoded model definition member.
    /// @return Editable definition tree without models or device caches.
    AssemblyDefinition read_definition(std::string_view p_data);
}  // namespace torchfea::archive
