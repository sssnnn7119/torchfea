#pragma once

#include "model/instance.h"
#include "model/reference_point.h"
#include "model/constraints/base.h"
#include "model/loads/base.h"
#include "model/boundarys/boundary_condition.h"

#include <map>
#include <memory>
#include <string>
#include <utility>

namespace torchfea
{
    /// Persistent component definitions and model parameters of one finite element problem.
    struct AssemblyDefinition
    {
        /// Creates an empty definition with exclusive ownership of registered inputs.
        AssemblyDefinition() = default;

        /// Requires explicit ownership transfer when reusing an assembly definition.
        ///
        /// @param[in] p_definition Source definition whose owned inputs cannot be implicitly copied.
        AssemblyDefinition(const AssemblyDefinition &p_definition) = delete;

        /// Transfers all registered definitions and parameter records from another definition.
        ///
        /// @param[in,out] p_definition Source relinquishing ownership of its registered inputs.
        AssemblyDefinition(AssemblyDefinition &&p_definition) noexcept = default;

        /// Requires explicit ownership transfer when replacing an assembly definition.
        ///
        /// @param[in] p_definition Source definition whose owned inputs cannot be implicitly copied.
        /// @return This definition; copy assignment is disabled.
        AssemblyDefinition &operator=(const AssemblyDefinition &p_definition) = delete;

        /// Replaces the registered inputs by transferring ownership from another definition.
        ///
        /// @param[in,out] p_definition Source relinquishing ownership of its registered inputs.
        /// @return This definition after ownership transfer.
        AssemblyDefinition &operator=(AssemblyDefinition &&p_definition) noexcept = default;

        std::map<std::string, std::pair<std::unique_ptr<const InstanceDefinition>,
                                        std::unique_ptr<const InstanceParameters>>>
            m_instances;  ///< Exclusively owned placement definitions and parameter records; both required.
        std::map<std::string, std::unique_ptr<const LoadDefinition>>
            m_loads;  ///< Exclusively owned load definitions; parameters belong to work conditions.
        std::map<std::string, std::pair<std::unique_ptr<const ReferencePointDefinition>,
                                        std::unique_ptr<const ReferencePointParameters>>>
            m_reference_points;  ///< Exclusively owned reference-point inputs; both required.
        std::map<std::string, std::pair<std::unique_ptr<const ConstraintDefinition>,
                                        std::unique_ptr<const ComponentParameters>>>
            m_constraints;  ///< Exclusively owned kinematic definitions and parameters; both required.
        std::map<std::string, std::pair<std::unique_ptr<const BoundaryDefinition>,
                                        std::unique_ptr<const ComponentParameters>>>
            m_boundaries;  ///< Exclusively owned boundary definitions and parameters; both required.
    };

    /// Owns the problem definition as a controller-managed model member.
    class Assembly final
    {
    public:
        /// Takes exclusive ownership of the named problem definition.
        ///
        /// @param[in] p_definition Move-only configuration transferred with std::move.
        explicit Assembly(AssemblyDefinition p_definition);

        /// Provides the current topology and referenced component names.
        ///
        /// @return Read-only configuration borrowed until replacement or assembly destruction.
        const AssemblyDefinition &get_definition() const
        {
            return this->m_definition;
        }

        /// Replaces the definition for the next runtime update.
        ///
        /// @param[in] p_definition Move-only configuration transferred with std::move for the next update.
        void set_definition(AssemblyDefinition p_definition);

    private:
        AssemblyDefinition m_definition;  ///< Persistent problem definition.
    };
}  // namespace torchfea
