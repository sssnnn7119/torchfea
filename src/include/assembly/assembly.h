#pragma once

#include "assembly/instance.h"
#include "assembly/work_condition.h"
#include "assembly/reference_point.h"
#include "assembly/constraints/base.h"
#include "assembly/loads/base.h"
#include "assembly/boundarys/boundary_condition.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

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

    /// Global residual and COO tangent of the same configuration.
    struct System
    {
        torch::Tensor m_force;    ///< Flat equilibrium residual.
        torch::Tensor m_indices;  ///< Row and column indices [2,nnz].
        torch::Tensor m_values;   ///< Tangent values [nnz].
    };

    /// Holds resolved components and performs global assembly for its owning model.
    class AssemblyRuntime final
    {
    public:
        /// Looks up the full-coordinate range of an instance or reference point.
        ///
        /// @param[in] p_name Registered instance name.
        /// @return Half-open offsets in full coordinates.
        std::pair<int64_t, int64_t> get_rgc_slice(const std::string &p_name) const;

        /// Looks up an instance in this calculation runtime.
        ///
        /// @param[in] p_name Registered instance name.
        /// @return Runtime instance.
        const InstanceRuntime &get_instance(const std::string &p_name) const;

        /// Looks up a resolved reference point by its registered name.
        ///
        /// @param[in] p_name Registered reference point name.
        /// @return Resolved six-coordinate reference point.
        const ReferencePointRuntime &get_reference_point(const std::string &p_name) const;

        /// Reports the device used by this calculation runtime.
        ///
        /// @return Resolved tensor device, with the current accelerator index fixed at construction.
        torch::Device get_device() const
        {
            return this->m_device;
        }

        /// Reports the generation of the geometry and equation layout.
        ///
        /// @return Generation of the coordinate layout and geometry.
        uint64_t get_revision() const
        {
            return this->m_revision;
        }

        /// Creates a zero initial guess for the independent displacements.
        ///
        /// @return Zero initial reduced coordinates.
        torch::Tensor get_initial_gc() const;

        /// Applies an absolute parent-to-target load continuation fraction.
        ///
        /// @param[in] p_start Parent condition, null for the root.
        /// @param[in] p_target Target condition with a value for each load; only load runtimes are changed.
        /// @param[in] p_alpha Absolute continuation fraction.
        void apply(const WorkCondition *p_start, const WorkCondition &p_target, double p_alpha);

        /// Reconstructs full displacements from independent coordinates.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return All displacements with prescribed zeros inserted.
        torch::Tensor gc_to_rgc(const torch::Tensor &p_gc) const;

        /// Assembles the full residual including prescribed-coordinate reactions.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Full internal minus external force, including reactions.
        torch::Tensor assemble_rgc_force(const torch::Tensor &p_gc) const;

        /// Assembles the equilibrium residual on independent coordinates.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Residual on independent components.
        torch::Tensor assemble_gc_force(const torch::Tensor &p_gc) const;

        /// Assembles the full residual and its COO tangent.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Full residual and tangent.
        System assemble_rgc_system(const torch::Tensor &p_gc) const;

        /// Assembles the reduced residual and its consistent COO tangent.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Reduced residual and tangent.
        System assemble_gc_system(const torch::Tensor &p_gc) const;

        /// Evaluates total internal energy minus external load potential.
        ///
        /// @param[in] p_gc Reduced displacements.
        /// @return Internal energy minus external load potential.
        torch::Tensor total_potential_energy(const torch::Tensor &p_gc) const;

    private:
        friend class Assembly;
        /// Resolved components, cached masks and equation layout for one analysis.
        struct State
        {
            std::map<std::string, std::unique_ptr<InstanceRuntime>>
                m_instances;                                                  ///< Owned resolved placements.
            std::map<std::string, std::unique_ptr<BaseLoadRuntime>> m_loads;  ///< Resolved loads.
            std::map<std::string, std::unique_ptr<ReferencePointRuntime>>
                m_points;  ///< Owned reference points.
            std::vector<std::unique_ptr<BaseConstraintRuntime>>
                m_constraints;                                            ///< Kinematic execution order.
            std::vector<std::unique_ptr<BoundaryRuntime>> m_boundaries;   ///< Resolved boundary masks.
            std::map<std::string, std::pair<int64_t, int64_t>> m_slices;  ///< Full coordinate ranges.
            torch::Tensor m_fixed;    ///< Explicitly prescribed full coordinates.
            torch::Tensor m_free;     ///< Free full-coordinate indices.
            torch::Tensor m_inverse;  ///< Full-to-reduced index, -1 for fixed components.
        };
        const Assembly &m_assembly;    ///< Borrowed owner, valid for this runtime's entire lifetime.
        const torch::Device m_device;  ///< Resolved tensor device fixed by the owning assembly.
        uint64_t m_revision = 0;       ///< Incremented after a successful geometry update.
        State m_state;  ///< Prepared components and equation layout replaced after a successful update.

        /// Constructs the calculation runtime borrowing its owning assembly.
        ///
        /// @param[in] p_assembly Owning model, valid for this runtime's entire lifetime.
        /// @param[in] p_device Requested device; an unspecified accelerator index resolves to the current one.
        AssemblyRuntime(const Assembly &p_assembly, torch::Device p_device);

        /// Rebuilds prepared components and numbering, retaining previous data if preparation fails.
        void update();

        /// Resolves components and constructs geometry caches and equation numbering.
        void _build();

        /// Accumulates full-coordinate force entries and the optional COO tangent.
        ///
        /// @param[in] p_gc Flat independent displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Full residual and optional tangent COO indices and values.
        System _assemble(const torch::Tensor &p_gc, bool p_tangent) const;
    };

}  // namespace torchfea
