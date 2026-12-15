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
#include <string_view>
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

        AssemblyParameters m_parameters; ///< Initial Assembly inputs.

        /// Adds a part to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        std::string add_part(PartDefinition p_definition, std::string p_name = {})
        {
            return _add(this->m_parts_def, std::move(p_definition), std::move(p_name));
        }

        /// Replaces the named part's coordinates while retaining its topology.
        /// @param[in] p_name Existing part name.
        /// @param[in] p_parameters Reference nodes for the new design.
        void set_part_parameters(const std::string &p_name, PartParameters p_parameters);

        /// @param[in] p_data Serialized assembly definition in archive field order.
        /// @return The FNV-1a identity of the definition as 16 lowercase hexadecimal digits.
        static std::string model_hash(std::string_view p_data);

        /// @return Stable identity of the serialized model, independent of the solver and work conditions.
        std::string get_model_hash() const;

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
        template <class D> std::string add_load(D p_definition, std::string p_name = {})
        {
            return _add(this->m_loads_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds a constraint to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        template <class D> std::string add_constraint(D p_definition, std::string p_name = {})
        {
            return _add(this->m_constraints_def, std::move(p_definition), std::move(p_name));
        }

        /// Adds a boundary to this definition.
        /// @param[in] p_definition Concrete definition to store.
        /// @param[in] p_name Optional unique name.
        /// @return Assigned name, generated when omitted.
        template <class D> std::string add_boundary(D p_definition, std::string p_name = {})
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
        void set_reference_point(std::shared_ptr<const ReferencePointDefinition> p_definition,
                                 const std::string &p_name)
        {
            TORCH_CHECK(p_definition && !p_name.empty(), "Expected a named reference_point definition.");
            this->m_reference_points_def.insert_or_assign(p_name, std::move(p_definition));
        }

        /// @param[in] p_name Child to remove.
        /// @return Whether the named reference point existed.
        bool delete_reference_point(const std::string &p_name)
        {
            return this->m_reference_points_def.erase(p_name) != 0;
        }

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

        /// Creates the assembly and binds its children, instance parts and load surfaces.
        ///
        /// @return An unnumbered model retaining the definition or a copy of a standalone definition.
        std::shared_ptr<Assembly> create_component() const;

        /// Writes the persistent fields of AssemblyDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const override;

        /// Restores AssemblyDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Editable definition, or an empty pointer for an unknown child type.
        static std::shared_ptr<AssemblyDefinition> deserialize(archive::Reader &p_in);

    private:
        std::map<std::string, std::shared_ptr<const PartDefinition>> m_parts_def; ///< Reference mesh definitions.
        std::map<std::string, std::shared_ptr<const InstanceDefinition>> m_instances_def; ///< Named placements.
        std::map<std::string, std::shared_ptr<const ReferencePointDefinition>>
            m_reference_points_def; ///< Named reference points.
        std::map<std::string, std::shared_ptr<const ConstraintDefinition>> m_constraints_def; ///< Kinematic relations.
        std::map<std::string, std::shared_ptr<const BoundaryDefinition>> m_boundaries_def; ///< Prescribed coordinates.
        std::map<std::string, std::shared_ptr<const LoadDefinition>>
            m_loads_def; ///< Targets; values come from work conditions.
    };

    /// Device-independent equation numbering fixed during assembly initialization.
    struct CoordinateLayout
    {
        std::vector<uint8_t> m_fixed;                ///< Prescribed coordinate mask, empty without boundaries.
        std::vector<int64_t> m_free;                 ///< GC to RGC map.
        std::vector<int64_t> m_inverse;              ///< RGC to GC map, with -1 for eliminated coordinates.
        std::vector<std::string> m_constraint_order; ///< Drivers before their dependent constraints.
    };

    /// Owns the model components and the working state for one calculation.
    class Assembly final : public Component, public std::enable_shared_from_this<Assembly>
    {
    public:
        using Model = Assembly;                ///< Concrete model.
        using Definition = AssemblyDefinition; ///< Persistent inputs.
        using Parameters = AssemblyParameters; ///< Working inputs.

        /// Creates a local assembly, transferring only device-dependent tensors.
        /// @param[in] p_device Target calculation device.
        /// @param[in] p_share_components Share prepared read-only components on the same device.
        /// Pass false before preparing an independent model from updated inputs.
        /// @return Independent load bindings and workspace with shared read-only inputs.
        std::shared_ptr<Assembly> shallow_copy(torch::Device p_device, bool p_share_components = true) const;

        /// Reads the topology used to construct the current assembly and its child models.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// @return Identity of the model inputs used in this calculation.
        std::string get_model_hash() const;

        /// Returns the empty parameter record used by this assembly topology.
        ///
        /// @return A separate parameter record with no continuous fields.
        Parameters get_parameters() const { return {}; }

        /// Accepts the empty input record for this assembly topology without changing its topology.
        ///
        /// @param[in] p_parameters Empty parameter record for this component type.
        /// @throws c10::Error If the record does not match this model's Parameters type.
        void set_parameters(const ComponentParameters &p_parameters);

        /// Identifies this assembly as the root of the model tree.
        ///
        /// @return Empty parent of the assembly root.
        std::weak_ptr<const void> get_parent() const noexcept { return {}; }

        /// Looks up a named part model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        Part &get_part(const std::string &p_name) { return *this->m_parts.at(p_name); }

        /// Inspects a named part in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered part name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const Part &get_part(const std::string &p_name) const { return *this->m_parts.at(p_name); }

        /// Looks up a named instance model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        Instance &get_instance(const std::string &p_name) { return *this->m_instances.at(p_name); }

        /// Inspects a named instance in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered instance name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const Instance &get_instance(const std::string &p_name) const { return *this->m_instances.at(p_name); }

        /// Looks up a named reference point model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        ReferencePoint &get_reference_point(const std::string &p_name) { return *this->m_reference_points.at(p_name); }

        /// Inspects a named reference point in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered reference point name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const ReferencePoint &get_reference_point(const std::string &p_name) const
        {
            return *this->m_reference_points.at(p_name);
        }

        /// Looks up a named load model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseLoad &get_load(const std::string &p_name) { return *this->m_loads.at(p_name); }

        /// Inspects a named load in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered load name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const BaseLoad &get_load(const std::string &p_name) const { return *this->m_loads.at(p_name); }

        /// Looks up a named constraint model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseConstraint &get_constraint(const std::string &p_name) { return *this->m_constraints.at(p_name); }

        /// Inspects a named constraint in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered constraint name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const BaseConstraint &get_constraint(const std::string &p_name) const
        {
            return *this->m_constraints.at(p_name);
        }

        /// Looks up a named boundary model.
        ///
        /// @param[in] p_name Registered name; unknown names raise std::out_of_range.
        /// @return Model borrowed from the assembly.
        BaseBoundary &get_boundary(const std::string &p_name) { return *this->m_boundaries.at(p_name); }

        /// Inspects a named boundary in the current assembly without creating a model.
        ///
        /// @param[in] p_name Registered boundary name.
        /// @return Read-only model borrowed from the current assembly.
        /// @throws std::out_of_range If the name is unknown.
        const BaseBoundary &get_boundary(const std::string &p_name) const { return *this->m_boundaries.at(p_name); }

        /// Assigns coordinate ranges, orders constraints and applies the boundary mask.
        void initialize();

        /// @return Full coordinate count before boundary and constraint elimination.
        uint64_t get_num_rgc_dofs() const noexcept { return this->m_layout->m_inverse.size(); }

        /// @return Half-open range spanning all assembly members.
        std::pair<int64_t, int64_t> get_rgc_slice() const noexcept
        {
            return {0, static_cast<int64_t>(this->get_num_rgc_dofs())};
        }

        /// @return Independent coordinate count after elimination.
        uint64_t get_num_gc_dofs() const { return this->m_layout->m_free.size(); }

        /// @return Full-coordinate indices in GC order, borrowed from the model.
        const std::vector<int64_t> &get_free_rgc_indices() const { return this->m_layout->m_free; }

        /// @param[in] p_name Instance or reference point name.
        /// @return Half-open full-coordinate interval.
        std::pair<int64_t, int64_t> get_rgc_slice(const std::string &p_name) const;

        /// @return Fresh float64 vector of zero independent displacements on the assembly device.
        torch::Tensor get_initial_gc() const;

        /// Binds interpolated parameters for the current trial.
        /// @param[in] p_start Parent work condition, empty at a root.
        /// @param[in] p_target Target work condition.
        /// @param[in] p_alpha Progress from start to target.
        void apply(const WorkCondition *p_start, const WorkCondition &p_target, double p_alpha);

        /// @return Independent CPU snapshot of the currently applied load parameters.
        WorkCondition get_work_condition() const { return this->m_work_condition.detached_copy(); }

        /// Isolates selected load parameters for Jacobian calculations on this CPU assembly.
        /// @param[in] p_names Load names in Jacobian column order.
        /// @return Differentiable leaf tensors bound to the selected loads.
        std::vector<torch::Tensor> enable_load_gradients(const std::vector<std::string> &p_names);

        /// @return Whether this assembly has a displacement workspace.
        bool is_prepared() const noexcept { return this->m_rgc.defined(); }

        /// Copies the last evaluated RGC, which may be a trial state. Use gc_to_rgc(result.m_gc) for a solved
        /// step.
        ///
        /// @return Detached copy of the last evaluated full displacements, initially zero.
        torch::Tensor get_rgc() const
        {
            return this->is_prepared() ? this->m_rgc.clone()
                                       : torch::zeros({static_cast<int64_t>(this->get_num_rgc_dofs())}, torch::kDouble);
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
        torch::Tensor assemble_rgc_force(const torch::Tensor &p_gc) const
        {
            return this->_assemble(this->_update_rgc(p_gc), false).m_force;
        }

        /// Transfers dependent forces to their drivers and selects the residual rows solved by Newton iteration.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Residual on independent components.
        torch::Tensor assemble_gc_force(const torch::Tensor &p_gc) const
        {
            return this->_assemble_gc(p_gc, false).m_force;
        }

        /// Assembles the full residual and tangent before removing prescribed rows or applying constraint
        /// mappings.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Residual [num_rgc], zero-based COO indices [2,nnz] and tangent values [nnz].
        System assemble_rgc_system(const torch::Tensor &p_gc) const
        {
            return this->_assemble(this->_update_rgc(p_gc), true);
        }

        /// Applies constraint and boundary mappings to both the residual and tangent for the Newton solve.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Residual [num_gc], zero-based COO indices [2,nnz] and tangent values [nnz].
        System assemble_gc_system(const torch::Tensor &p_gc) const { return this->_assemble_gc(p_gc, true); }

        /// Evaluates the scalar potential used to accept or reject a trial displacement during line search.
        ///
        /// @param[in] p_gc Flat float64 vector [num_gc] on this worker's device.
        /// @return Scalar internal energy minus the sum of load potentials.
        torch::Tensor total_potential_energy(const torch::Tensor &p_gc) const;

        /// Rebuilds integration data, placements and geometry caches on the CPU model.
        /// The previous work condition is unbound even if preparation fails.
        void prepare() override;

    private:
        std::shared_ptr<const AssemblyDefinition> m_definition; ///< Retained topology.

        std::map<std::string, std::shared_ptr<Part>> m_parts;                      ///< Named source meshes.
        std::map<std::string, std::shared_ptr<Instance>> m_instances;              ///< Part placements.
        std::map<std::string, std::shared_ptr<ReferencePoint>> m_reference_points; ///< Reference nodes.
        std::map<std::string, std::shared_ptr<BaseLoad>> m_loads;                  ///< Load models.
        std::map<std::string, std::shared_ptr<BaseConstraint>> m_constraints;      ///< Kinematic models.
        std::map<std::string, std::shared_ptr<BaseBoundary>> m_boundaries;         ///< Boundary models.
        std::shared_ptr<CoordinateLayout> m_layout; ///< Numbering fixed at initialization.
        torch::Tensor m_fixed;                      ///< Prescribed coordinate mask.
        torch::Tensor m_free;                       ///< Independent coordinate indices.
        torch::Tensor m_inverse;                    ///< Full to reduced index map.
        torch::Tensor m_rgc;                        ///< Private worker displacement buffer.
        WorkCondition m_work_condition;             ///< Active load parameters owned by this worker.
        std::vector<std::shared_ptr<const BaseConstraint>> m_ordered_constraints; ///< Driver-first order.

        /// Creates an empty destination for shallow_copy().
        Assembly() = default;

        /// Binds direct children once shared ownership exists, resolving instances before loads.
        void _bind_children();

        /// Reconstructs full coordinates in this worker's buffer and isolates live autograd graphs.
        ///
        /// @param[in] p_gc Independent displacements on the calculation device.
        /// @return Full displacements for the current evaluation, borrowed during numeric solves.
        torch::Tensor _update_rgc(const torch::Tensor &p_gc) const;

        /// Accumulates full-coordinate force entries and the optional COO tangent.
        ///
        /// @param[in] p_rgc Reconstructed full displacements on the calculation device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Full residual and optional tangent COO indices and values.
        System _assemble(const torch::Tensor &p_rgc, bool p_tangent) const;

        /// Eliminates prescribed and dependent coordinates from the assembled contributions.
        /// @param[in] p_gc Independent displacements on the calculation device.
        /// @param[in] p_tangent Include the tangent in the reduction.
        /// @return Reduced residual and optional tangent in GC order.
        System _assemble_gc(const torch::Tensor &p_gc, bool p_tangent) const;

        /// Constructs the named CPU models from the borrowed definition tree.
        ///
        /// @param[in] p_definition Shared ownership of the immutable definition tree.
        explicit Assembly(std::shared_ptr<const AssemblyDefinition> p_definition);

        friend class inp::FeaInp;

        friend struct AssemblyDefinition;
    };
} // namespace torchfea
