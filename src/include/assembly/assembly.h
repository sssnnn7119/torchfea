#pragma once

#include "assembly/instance.h"
#include "assembly/work_condition.h"
#include "assembly/reference_point.h"
#include "assembly/constraints/base.h"
#include "assembly/loads/base.h"
#include "assembly/boundarys/boundary_condition.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    namespace inp
    {
        class FeaInp;
    }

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
            m_instances; ///< Exclusively owned placement definitions and parameter records; both required.
        std::map<std::string, std::unique_ptr<const LoadDefinition>>
            m_loads; ///< Exclusively owned load definitions; parameters belong to work conditions.
        std::map<std::string, std::pair<std::unique_ptr<const ReferencePointDefinition>,
                                        std::unique_ptr<const ReferencePointParameters>>>
            m_reference_points; ///< Exclusively owned reference-point inputs; both required.
        std::map<std::string, std::pair<std::unique_ptr<const ConstraintDefinition>,
                                        std::unique_ptr<const ComponentParameters>>>
            m_constraints; ///< Exclusively owned kinematic definitions and parameters; both required.
        std::map<std::string, std::pair<std::unique_ptr<const BoundaryDefinition>,
                                        std::unique_ptr<const ComponentParameters>>>
            m_boundaries; ///< Exclusively owned boundary definitions and parameters; both required.
    };

    /// Owns the problem inputs and their device-indexed calculation runtimes.
    class Assembly final
    {
    public:
        /// Takes ownership of the problem inputs and constructs their named CPU models.
        ///
        /// @param[in] p_definition Move-only configuration transferred with std::move.
        /// @param[in] p_parts Named source meshes, including parts without an instance.
        explicit Assembly(AssemblyDefinition p_definition,
                          std::map<std::string, std::shared_ptr<Part>> p_parts = {});

        /// Looks up a named part model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        Part &get_part(const std::string &p_name) const;

        /// Looks up a named instance model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        Instance &get_instance(const std::string &p_name) const;

        /// Looks up a named reference point model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        ReferencePoint &get_reference_point(const std::string &p_name) const;

        /// Looks up a named load model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseLoad &get_load(const std::string &p_name) const;

        /// Looks up a named constraint model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseConstraint &get_constraint(const std::string &p_name) const;

        /// Looks up a named boundary model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseBoundary &get_boundary(const std::string &p_name) const;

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
        /// @return Read-only configuration borrowed for the lifetime of the assembly.
        const AssemblyDefinition &get_definition() const
        {
            return this->m_definition;
        }

        /// Obtains the runtime for a device, creating its slot on first access.
        ///
        /// @param[in] p_device Requested calculation device, CPU by default.
        /// @return Borrowed runtime, valid until its next rebuild or assembly destruction.
        AssemblyRuntime &get_runtime(torch::Device p_device = torch::kCPU);

        /// Reads an existing device runtime.
        ///
        /// @param[in] p_device Previously registered device, CPU by default.
        /// @return Borrowed runtime, valid until its next rebuild or assembly destruction.
        const AssemblyRuntime &get_runtime(torch::Device p_device = torch::kCPU) const;

        /// Clears every device tree and builds fresh runtimes for the requested job.
        ///
        /// @param[in] p_devices Requested devices, defaulting to CPU. Aliases and repeated entries share one tree.
        void build_runtimes(const std::vector<torch::Device> &p_devices = {torch::kCPU});

    private:
        friend class inp::FeaInp;
        friend class StaticImplicitSolver;

        /// Releases all device trees and the snapshots held by reachable CPU models.
        void _clear_runtimes();

        /// Prepares one device while retaining the other registered device trees.
        ///
        /// @param[in] p_device Concrete calculation device.
        /// @return Newly registered runtime.
        AssemblyRuntime &_prepare_device(torch::Device p_device);

        /// Constructs and links one device tree in dependency order.
        ///
        /// @param[in] p_device Concrete calculation device.
        /// @param[in,out] p_build Preparation shared by all requested trees.
        /// @return Completed assembly runtime with resolved numbering.
        std::shared_ptr<AssemblyRuntime> _build_runtime(torch::Device p_device, RuntimeBuild &p_build);

        std::map<std::string, std::shared_ptr<Part>> m_parts;                      ///< Named source meshes.
        std::map<std::string, std::unique_ptr<Instance>> m_instances;              ///< Part placements.
        std::map<std::string, std::unique_ptr<ReferencePoint>> m_reference_points; ///< Reference nodes.
        std::map<std::string, std::unique_ptr<BaseLoad>> m_loads;                  ///< Load models.
        std::map<std::string, std::unique_ptr<BaseConstraint>> m_constraints;      ///< Kinematic models.
        std::map<std::string, std::unique_ptr<BaseBoundary>> m_boundaries;         ///< Boundary models.

        uint64_t m_next_revision = 0; ///< Next generation assigned to a prepared device tree.
        const AssemblyDefinition m_definition;                                                ///< Persistent problem definition.
        std::unordered_map<torch::Device, std::shared_ptr<AssemblyRuntime>> m_runtimes; ///< Device slots.
    };

    /// Global residual and COO tangent of the same configuration.
    struct System
    {
        torch::Tensor m_force;   ///< Flat equilibrium residual.
        torch::Tensor m_indices; ///< Row and column indices [2,nnz].
        torch::Tensor m_values;  ///< Tangent values [nnz].
    };

    /// Holds resolved components and performs global assembly for its owning model.
    class AssemblyRuntime final : public Runtime
    {
        friend class Assembly;

        /// Allows Assembly to construct a device slot before linking child runtimes.
        class BuildKey
        {
            friend class Assembly;
            /// Grants construction access to the owning model.
            explicit BuildKey() = default;
        };

    public:
        /// Provides the source model shared by this assembly's device runtimes.
        ///
        /// @return Owning assembly with its current definition and named parts.
        const Assembly &get_assembly() const
        {
            return this->m_assembly;
        }

        /// Constructs the calculation runtime borrowing its owning assembly.
        ///
        /// @param[in] p_key Construction access held by Assembly.
        /// @param[in] p_assembly Owning model, valid for this runtime's entire lifetime.
        /// @param[in] p_device Requested device; an unspecified accelerator index resolves to the current one.
        AssemblyRuntime(BuildKey p_key, Assembly &p_assembly, torch::Device p_device);

        /// Shares prepared geometry and constructs independent load state for a worker.
        ///
        /// @param[in] p_source Prepared device runtime.
        AssemblyRuntime(const AssemblyRuntime &p_source);

        /// Looks up the full-coordinate range of an instance or reference point.
        ///
        /// @param[in] p_name Registered instance name.
        /// @return Half-open offsets in full coordinates.
        std::pair<int64_t, int64_t> get_rgc_slice(const std::string &p_name) const;

        /// Looks up the prepared reference mesh of a named part.
        ///
        /// @param[in] p_name Registered source part name.
        /// @return Device-local part snapshot.
        const PartRuntime &get_part(const std::string &p_name) const;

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

        /// Looks up a named load runtime.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Read-only calculation runtime.
        const BaseLoadRuntime &get_load(const std::string &p_name) const;

        /// Looks up a named constraint runtime.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Read-only calculation runtime.
        const BaseConstraintRuntime &get_constraint(const std::string &p_name) const;

        /// Looks up a named boundary runtime.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Read-only calculation runtime.
        const BoundaryRuntime &get_boundary(const std::string &p_name) const;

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
        friend class StaticImplicitSolver;

        /// Resolved components, cached masks and equation layout for one analysis.
        struct State
        {
            std::map<std::string, std::shared_ptr<const PartRuntime>> m_parts_runtimes; ///< Registered reference meshes.
            std::map<std::string, std::shared_ptr<const InstanceRuntime>>
                m_instances_runtimes; ///< Owned resolved placements.
            std::map<std::string, std::shared_ptr<const ReferencePointRuntime>>
                m_reference_points_runtimes; ///< Owned reference points.
            std::map<std::string, std::shared_ptr<const BaseConstraintRuntime>>
                m_constraints_runtimes;                                                          ///< Named constraint calculations.
            std::vector<std::reference_wrapper<const BaseConstraintRuntime>> m_constraint_order; ///< Dependency order.
            std::map<std::string, std::shared_ptr<const BoundaryRuntime>> m_boundaries_runtimes;       ///< Resolved boundary masks.
            std::map<std::string, std::pair<int64_t, int64_t>> m_slices;                         ///< Full coordinate ranges.
            torch::Tensor m_fixed;                                                               ///< Explicitly prescribed full coordinates.
            torch::Tensor m_free;                                                                ///< Free full-coordinate indices.
            torch::Tensor m_inverse;                                                             ///< Full-to-reduced index, -1 for fixed components.
        };
        Assembly &m_assembly;                                                     ///< Borrowed owner, valid for this runtime's entire lifetime.
        uint64_t m_revision = 0;                                                  ///< Generation of this device tree.
        std::map<std::string, std::shared_ptr<BaseLoadRuntime>> m_loads_runtimes; ///< Private continuation state.
        std::shared_ptr<State> m_state;                                           ///< Prepared components and equation layout replaced after a successful update.

        /// Computes the independent coordinate numbering from linked runtime contributions.
        ///
        /// @param[in] p_count Total full coordinates owned by instances and reference points.
        void _number_dofs(int64_t p_count);

        /// Accumulates full-coordinate force entries and the optional COO tangent.
        ///
        /// @param[in] p_gc Flat independent displacement vector on the runtime device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Full residual and optional tangent COO indices and values.
        System _assemble(const torch::Tensor &p_gc, bool p_tangent) const;
    };

} // namespace torchfea
