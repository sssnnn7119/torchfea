#pragma once

#include "assembly/boundarys/boundary_condition.h"
#include "assembly/constraints/base.h"
#include "assembly/instance.h"
#include "assembly/loads/base.h"
#include "assembly/reference_point.h"
#include "assembly/work_condition.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace torchfea
{
    class Assembly;

    namespace inp
    {
        class FeaInp;
    }

    /// Global residual and COO tangent of the same configuration.
    struct System
    {
        torch::Tensor m_force;   ///< Flat equilibrium residual.
        torch::Tensor m_indices; ///< Row and column indices [2,nnz].
        torch::Tensor m_values;  ///< Tangent values [nnz].
    };

    class AssemblyRuntime;

    /// Continuous inputs of Assembly, currently empty.
    struct AssemblyParameters final : EmptyParameters
    {
        using Model = Assembly; ///< Model accepting these inputs.

        /// Creates an empty record for a working parameter copy.
        ///
        /// @return Independent working parameters.
        AssemblyParameters clone() const { return *this; }

        /// Creates an empty record for model initialization.
        ///
        /// @return Independent initial parameters.
        AssemblyParameters detached() const { return *this; }
    };

    /// Persistent component definitions and model parameters of one finite element problem.
    struct AssemblyDefinition : ComponentDefinition, std::enable_shared_from_this<AssemblyDefinition>
    {
        using Model = Assembly; ///< Model created by this definition.

        using Parent = void; ///< Root of the model tree.

        AssemblyParameters m_parameters;                                                               ///< Initial Assembly inputs.

        /// Adds a part to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        std::string add_part(PartDefinition p_definition, std::string p_name = {})
        {
            return _add(this->m_parts_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds an instance to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        std::string add_instance(InstanceDefinition p_definition, std::string p_name = {})
        {
            return _add(this->m_instances_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds a reference point to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        std::string add_reference_point(ReferencePointDefinition p_definition, std::string p_name = {})
        {
            return _add(this->m_reference_points_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds a load to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        template<class D>
        std::string add_load(D p_definition, std::string p_name = {})
        {
            return _add(this->m_loads_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds a constraint to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        template<class D>
        std::string add_constraint(D p_definition, std::string p_name = {})
        {
            return _add(this->m_constraints_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds a boundary to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        template<class D>
        std::string add_boundary(D p_definition, std::string p_name = {})
        {
            return _add(this->m_boundaries_def, std::move(p_definition), std::move(p_name));
        }

        /// @return Read-only registry of named parts.
        const auto &get_parts() const noexcept { return this->m_parts_def; }

        /// Retains an existing immutable part definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_part(std::shared_ptr<const PartDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named part definition.");
            this->m_parts_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named part existed.
        bool delete_part(const std::string &p_name) { return this->m_parts_def.erase(p_name) != 0; }

        /// @return Read-only registry of named instances.
        const auto &get_instances() const noexcept { return this->m_instances_def; }

        /// Retains an existing immutable instance definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_instance(std::shared_ptr<const InstanceDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named instance definition.");
            this->m_instances_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named instance existed.
        bool delete_instance(const std::string &p_name) { return this->m_instances_def.erase(p_name) != 0; }

        /// @return Read-only registry of named reference points.
        const auto &get_reference_points() const noexcept { return this->m_reference_points_def; }

        /// Retains an existing immutable reference point definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_reference_point(std::shared_ptr<const ReferencePointDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named reference_point definition.");
            this->m_reference_points_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named reference point existed.
        bool delete_reference_point(const std::string &p_name) { return this->m_reference_points_def.erase(p_name) != 0; }

        /// @return Read-only registry of named constraints.
        const auto &get_constraints() const noexcept { return this->m_constraints_def; }

        /// Retains an existing immutable constraint definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_constraint(std::shared_ptr<const ConstraintDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named constraint definition.");
            this->m_constraints_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named constraint existed.
        bool delete_constraint(const std::string &p_name) { return this->m_constraints_def.erase(p_name) != 0; }

        /// @return Read-only registry of named boundaries.
        const auto &get_boundaries() const noexcept { return this->m_boundaries_def; }

        /// Retains an existing immutable boundary definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_boundary(std::shared_ptr<const BoundaryDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named boundary definition.");
            this->m_boundaries_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named boundary existed.
        bool delete_boundary(const std::string &p_name) { return this->m_boundaries_def.erase(p_name) != 0; }

        /// @return Read-only registry of named loads.
        const auto &get_loads() const noexcept { return this->m_loads_def; }

        /// Retains an existing immutable load definition, replacing the named entry.
        /// @param[in] p_definition Shared definition from an archive or binding.
        /// @param[in] p_name Explicit child name.
        void set_load(std::shared_ptr<const LoadDefinition> p_definition, const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named load definition.");
            this->m_loads_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named load existed.
        bool delete_load(const std::string &p_name) { return this->m_loads_def.erase(p_name) != 0; }

        /// Creates the assembly and all its child models. Call bind_parents() before preparing runtimes.
        ///
        /// @return An unnumbered model retaining the definition or a copy of a standalone definition.
        std::shared_ptr<Assembly> create_component() const;

        /// Writes the persistent fields of AssemblyDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const;

        /// Restores AssemblyDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without any runtime state.
        static AssemblyDefinition deserialize(archive::Reader &p_in);

    private:
        std::map<std::string, std::shared_ptr<const PartDefinition>> m_parts_def;                      ///< Reference mesh definitions.
        std::map<std::string, std::shared_ptr<const InstanceDefinition>> m_instances_def;              ///< Named placements.
        std::map<std::string, std::shared_ptr<const ReferencePointDefinition>> m_reference_points_def; ///< Named reference points.
        std::map<std::string, std::shared_ptr<const ConstraintDefinition>> m_constraints_def; ///< Kinematic relations.
        std::map<std::string, std::shared_ptr<const BoundaryDefinition>> m_boundaries_def;    ///< Prescribed coordinates.
        std::map<std::string, std::shared_ptr<const LoadDefinition>>
            m_loads_def;                                                                      ///< Targets; values come from work conditions.
    };

    /// Owns the resolved device tree and performs global assembly independently of the source model.
    /// Coordinate reconstruction, force, tangent and energy queries overwrite this worker's RGC buffer.
    /// Use separate worker runtimes for concurrent evaluations.
    class AssemblyRuntime final : public Runtime
    {
    public:
        using Model = Assembly; ///< Model preparing this snapshot.

        /// Shares geometry and index maps with the source but gives the worker its own load state and RGC buffer.
        ///
        /// @param[in] p_source Prepared device runtime.
        AssemblyRuntime(const AssemblyRuntime &p_source);

        /// Prevents memberwise assignment from aliasing another worker's RGC buffer and load state.
        AssemblyRuntime &operator=(const AssemblyRuntime &) = delete;

        /// Reports the length of this worker's full displacement buffer.
        ///
        /// @return Number of full coordinates allocated for all assembly components.
        uint64_t get_num_rgc_dofs() const
        {
            return static_cast<uint64_t>(this->m_rgc.numel());
        }

        /// Reports the length required for a reduced displacement vector passed to this worker.
        ///
        /// @return Number of independent coordinates after constraints and boundaries.
        uint64_t get_num_gc_dofs() const
        {
            return static_cast<uint64_t>(this->m_state.m_free.numel());
        }

        /// @return Independent int64 vector mapping each GC row to its full RGC coordinate.
        torch::Tensor get_free_rgc_indices() const { return this->m_state.m_free.clone(); }

        /// Locates an instance or reference point in the full vector, before constraint and boundary elimination.
        ///
        /// @param[in] p_name Registered instance or reference point name.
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

        /// Accesses this worker's load state to update its inputs or enable differentiation.
        ///
        /// @param[in] p_name Registered load in this worker's private load state.
        /// @return Mutable load runtime for work-condition differentiation.
        BaseLoadRuntime &get_load(const std::string &p_name) { return *this->m_loads_runtime.at(p_name); }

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

        /// Creates a zero root guess in the independent coordinate order of this worker.
        ///
        /// @return Zero initial reduced coordinates.
        torch::Tensor get_initial_gc() const;

        /// Updates the worker load parameters for one trial fraction. Each load controls how its target is
        /// applied.
        ///
        /// @param[in] p_start Parent condition, null for the root.
        /// @param[in] p_target Target condition with a value for each load; only load runtimes are changed.
        /// @param[in] p_alpha Trial fraction in [0,1] measured from the parent state.
        void apply(const WorkCondition *p_start, const WorkCondition &p_target, double p_alpha);

        /// Copies the last evaluated RGC, which may be a trial state. Use gc_to_rgc(result.m_gc) for a solved
        /// step.
        ///
        /// @return Detached copy of the last evaluated full displacements, initially zero.
        torch::Tensor get_rgc() const
        {
            return this->m_rgc.clone();
        }

        /// Updates the worker buffer from GC, reconstructs dependent coordinates in order and zeros fixed entries.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Independent, differentiable snapshot of all displacements with prescribed zeros inserted.
        torch::Tensor gc_to_rgc(const torch::Tensor &p_gc) const;

        /// Evaluates internal minus external forces before constraint elimination, retaining reaction forces.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Full internal minus external force, including reactions.
        torch::Tensor assemble_rgc_force(const torch::Tensor &p_gc) const;

        /// Transfers dependent forces to their drivers and selects the residual rows solved by Newton iteration.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Residual on independent components.
        torch::Tensor assemble_gc_force(const torch::Tensor &p_gc) const;

        /// Assembles the full residual and tangent before removing prescribed rows or applying constraint
        /// mappings.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Residual [num_rgc], zero-based COO indices [2,nnz] and tangent values [nnz].
        System assemble_rgc_system(const torch::Tensor &p_gc) const;

        /// Applies constraint and boundary mappings to both the residual and tangent for the Newton solve.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Residual [num_gc], zero-based COO indices [2,nnz] and tangent values [nnz].
        System assemble_gc_system(const torch::Tensor &p_gc) const;

        /// Evaluates the scalar potential used to accept or reject a trial displacement during line search.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Scalar internal energy minus the sum of load potentials.
        torch::Tensor total_potential_energy(const torch::Tensor &p_gc) const;

    private:
        /// Resolved components, cached masks and equation layout for one analysis.
        struct State
        {
            std::map<std::string, std::shared_ptr<PartRuntime>>
                m_parts_runtime; ///< Registered reference meshes.
            std::map<std::string, std::shared_ptr<InstanceRuntime>>
                m_instances_runtime; ///< Owned resolved placements.
            std::map<std::string, std::shared_ptr<ReferencePointRuntime>>
                m_reference_points_runtime; ///< Owned reference points.
            std::map<std::string, std::shared_ptr<BaseConstraintRuntime>>
                m_constraints_runtime; ///< Named constraint calculations.
            std::vector<std::reference_wrapper<const BaseConstraintRuntime>>
                m_ordered_constraints_runtime; ///< Dependency order.
            std::map<std::string, std::shared_ptr<BoundaryRuntime>>
                m_boundaries_runtime;                                    ///< Resolved boundary masks.
            torch::Tensor m_fixed;                                       ///< Explicitly prescribed full coordinates.
            torch::Tensor m_free;                                        ///< Free full-coordinate indices.
            torch::Tensor m_inverse;                                     ///< Full-to-reduced index, -1 for fixed components.
        };

        uint64_t m_revision = 0; ///< Generation of this device tree.
        std::map<std::string, std::shared_ptr<BaseLoadRuntime>>
            m_loads_runtime; ///< Private continuation state.
        State m_state;       ///< Prepared components and equation layout replaced after a successful update.
        torch::Tensor m_rgc; ///< Worker-local float64 full coordinates, allocated once during numbering.

        /// Creates an empty device snapshot before Assembly links the component runtimes.
        ///
        /// @param[in] p_device Resolved device for this assembly.
        explicit AssemblyRuntime(torch::Device p_device);

        /// Reconstructs full coordinates in this worker's buffer and isolates live autograd graphs.
        ///
        /// @param[in] p_gc Independent displacements on the runtime device.
        /// @return Full displacements for the current evaluation, borrowed during numeric solves.
        torch::Tensor _update_rgc(const torch::Tensor &p_gc) const;

        /// Accumulates full-coordinate force entries and the optional COO tangent.
        ///
        /// @param[in] p_rgc Reconstructed full displacements on the runtime device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Full residual and optional tangent COO indices and values.
        System _assemble(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Assigns RGC ranges and builds the independent coordinate map before evaluating geometry.
        ///
        /// @param[in] p_previous Existing device snapshot for range consistency checks, null on the first device.
        void _build_dofs(const AssemblyRuntime *p_previous);

        /// Prepares shared integration data, placements and all geometry-dependent component caches.
        void initialize() override;

        friend class Assembly;
    };

    /// Owns the problem inputs and their device-indexed calculation runtimes.
    class Assembly final : public Component, public std::enable_shared_from_this<Assembly>
    {
    public:
        using Model = Assembly;                ///< Concrete model.
        using Definition = AssemblyDefinition; ///< Persistent inputs.
        using Parameters = AssemblyParameters; ///< Working inputs.
        using Runtime = AssemblyRuntime;       ///< Prepared snapshot.

        /// Reads the topology used to construct the current assembly and its child models.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definiition; }

        /// Returns the empty parameter record used by this assembly topology.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return this->m_parameters.clone(); }

        /// Accepts the empty input record for this assembly topology without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters) override;

        /// Retains the current device runtime independently of later assembly rebuilds.
        ///
        /// @param[in] p_device Prepared calculation device.
        /// @return Shared snapshot retained across subsequent builds.
        /// @throws std::out_of_range If this device has no prepared runtime.
        std::shared_ptr<const Runtime> get_shared_runtime(torch::Device p_device = torch::kCPU) const;

        /// Identifies this assembly as the root of the model tree.
        ///
        /// @return Empty parent of the assembly root.
        std::weak_ptr<const void> get_parent() const noexcept { return {}; }

        /// Keeps the parent identity stable for child models.
        ///
        /// @param[in] p_assembly Source model whose owned inputs and runtime cannot be copied.
        Assembly(const Assembly &p_assembly) = delete;

        /// Keeps child parent links valid for the lifetime of this assembly.
        ///
        /// @param[in,out] p_assembly Source model referenced by its child models.
        Assembly(Assembly &&p_assembly) = delete;

        /// Disables copy assignment to keep child references tied to this assembly.
        ///
        /// @param[in] p_assembly Source model whose owned inputs and runtime cannot be copied.
        Assembly &operator=(const Assembly &p_assembly) = delete;

        /// Disables move assignment to preserve child parent links.
        ///
        /// @param[in,out] p_assembly Source model referenced by its child models.
        Assembly &operator=(Assembly &&p_assembly) = delete;

        /// Releases the model tree and its shares of the device snapshots.
        ~Assembly();

        /// Looks up a named part model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        Part &get_part(const std::string &p_name);

        /// Inspects a named part in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered part name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const Part &get_part(const std::string &p_name) const;

        /// Looks up a named instance model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        Instance &get_instance(const std::string &p_name);

        /// Inspects a named instance in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered instance name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const Instance &get_instance(const std::string &p_name) const;

        /// Looks up a named reference point model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        ReferencePoint &get_reference_point(const std::string &p_name);

        /// Inspects a named reference point in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered reference point name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const ReferencePoint &get_reference_point(const std::string &p_name) const;

        /// Looks up a named load model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseLoad &get_load(const std::string &p_name);

        /// Inspects a named load in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered load name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const BaseLoad &get_load(const std::string &p_name) const;

        /// Looks up a named constraint model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseConstraint &get_constraint(const std::string &p_name);

        /// Inspects a named constraint in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered constraint name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const BaseConstraint &get_constraint(const std::string &p_name) const;

        /// Looks up a named boundary model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseBoundary &get_boundary(const std::string &p_name);

        /// Inspects a named boundary in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered boundary name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const BaseBoundary &get_boundary(const std::string &p_name) const;

        /// Accesses an existing device runtime without building or replacing any snapshot.
        ///
        /// @param[in] p_device Requested calculation device, CPU by default.
        /// @return Borrowed runtime, valid until its next rebuild or assembly destruction.
        /// @throws std::out_of_range If this device has no prepared runtime.
        AssemblyRuntime &get_runtime(torch::Device p_device = torch::kCPU) override;

        /// Reads an existing device runtime.
        ///
        /// @param[in] p_device Previously registered device, CPU by default.
        /// @return Borrowed runtime, valid until its next rebuild or assembly destruction.
        /// @throws std::out_of_range If this device has no prepared runtime.
        const AssemblyRuntime &get_runtime(torch::Device p_device = torch::kCPU) const override;

        /// Clears existing snapshots, then builds, numbers and prepares each distinct device tree.
        ///
        /// @param[in] p_devices Requested devices, defaulting to CPU. Aliases and repeated entries share one tree.
        void build_runtimes(const std::vector<torch::Device> &p_devices = {torch::kCPU});

        /// Binds each child to its direct owner before preparing runtimes, including elements, materials and surfaces.
        void bind_parents();

        /// Releases the snapshots of this model and its children.
        void clear_runtimes() override;

    private:
        std::shared_ptr<const AssemblyDefinition> m_definiition;                        ///< Retained topology.
        AssemblyParameters m_parameters;                                                ///< Independent working inputs.
        std::unordered_map<torch::Device, std::shared_ptr<AssemblyRuntime>> m_runtimes; ///< Snapshots by device.

        std::map<std::string, std::shared_ptr<Part>> m_parts;                      ///< Named source meshes.
        std::map<std::string, std::shared_ptr<Instance>> m_instances;              ///< Part placements.
        std::map<std::string, std::shared_ptr<ReferencePoint>> m_reference_points; ///< Reference nodes.
        std::map<std::string, std::shared_ptr<BaseLoad>> m_loads;                  ///< Load models.
        std::map<std::string, std::shared_ptr<BaseConstraint>> m_constraints;      ///< Kinematic models.
        std::map<std::string, std::shared_ptr<BaseBoundary>> m_boundaries;         ///< Boundary models.
        uint64_t m_next_revision = 0;                                              ///< Next generation assigned to a prepared device tree.

        /// Constructs the named CPU models from the borrowed definition tree.
        ///
        /// @param[in] p_definition Shared ownership of the immutable definition tree.
        explicit Assembly(std::shared_ptr<const AssemblyDefinition> p_definition);

        friend class inp::FeaInp;

        friend struct AssemblyDefinition;
    };
} // namespace torchfea
