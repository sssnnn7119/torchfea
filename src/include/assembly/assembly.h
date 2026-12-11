#pragma once

#include "assembly/instance.h"
#include "assembly/reference_point.h"
#include "assembly/constraints/base.h"
#include "assembly/loads/base.h"
#include "assembly/boundarys/boundary_condition.h"

#include <map>
#include <memory>
#include <string>
#include <utility>

namespace torchfea
{
    class AssemblyRuntime;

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

    /// Owns the problem inputs and their single calculation runtime.
    class Assembly final
    {
    public:
        /// Takes ownership of the problem inputs and creates an initially unprepared runtime.
        ///
        /// @param[in] p_definition Move-only configuration transferred with std::move.
        /// @param[in] p_device Device for geometry, coordinate mappings and assembled quantities.
        explicit Assembly(AssemblyDefinition p_definition, torch::Device p_device = torch::kCPU);

        /// Keeps this model and its runtime under exclusive ownership.
        ///
        /// @param[in] p_assembly Source model whose owned inputs and runtime cannot be copied.
        Assembly(const Assembly &p_assembly) = delete;

        /// Keeps the model address stable for its runtime's borrowed reference.
        ///
        /// @param[in,out] p_assembly Source model whose runtime retains its original address.
        Assembly(Assembly &&p_assembly) = delete;

        /// Keeps this model and its runtime under exclusive ownership.
        ///
        /// @param[in] p_assembly Source model whose owned inputs and runtime cannot be copied.
        /// @return This model; copy assignment is disabled.
        Assembly &operator=(const Assembly &p_assembly) = delete;

        /// Keeps the model address stable for its runtime's borrowed reference.
        ///
        /// @param[in,out] p_assembly Source model whose runtime retains its original address.
        /// @return This model; move assignment is disabled.
        Assembly &operator=(Assembly &&p_assembly) = delete;

        /// Releases the runtime before its source definition.
        ~Assembly();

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

        /// Provides access to this model's single calculation runtime.
        ///
        /// @return Runtime borrowed for this assembly's lifetime, stable across updates.
        AssemblyRuntime &get_runtime();

        /// Provides read-only access to this model's calculation runtime.
        ///
        /// @return Runtime borrowed for this assembly's lifetime, stable across updates.
        const AssemblyRuntime &get_runtime() const;

        /// Rebuilds component caches and numbering from the current inputs.
        /// A failed update raises an exception and preserves the previous runtime data and revision.
        void update();

    private:
        AssemblyDefinition m_definition;             ///< Persistent problem definition.
        std::unique_ptr<AssemblyRuntime> m_runtime;  ///< Single runtime borrowing this model.
    };
}  // namespace torchfea
