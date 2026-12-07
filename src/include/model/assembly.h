#pragma once
#include "bindings/definition_fields.h"
#include "model/boundarys/base.h"
#include "model/constraints/couple.h"
#include "model/loads/body_force.h"
#include "model/loads/contact.h"
#include "model/loads/joint.h"
#include "model/loads/penalty_dof.h"
#include "model/loads/pressure.h"
#include "model/loads/concentrate_force.h"
#include "model/loads/moment.h"
#include "model/loads/spring.h"
#include "model/part.h"
#include "model/reference_points.h"
#include "interfaces.h"
#include <ATen/core/Tensor.h>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <variant>

#include "types/sparse.h"
#include <array>
#include "model/loads/base.h"
namespace torchfea
{
    class AssemblyAnalysis;
    class MeshBuilder;
    struct PlacedMesh;
    class ReducedCoordinates;

    /// Captures the active objects and named load parameters of an equilibrium.
    struct WorkCondition : Serializable
    {
        using Flags = c10::Dict<std::string, std::optional<bool>>;
        using LoadInfo = c10::Dict<std::string, at::Tensor>;

        LoadInfo load_info; ///< Parameter tensor for each named load in registration order.
        Flags ins_enabled; ///< Activation state of each named instance.
        Flags load_enabled; ///< Activation state of each named load.
        Flags constraint_enabled; ///< Activation state of each named constraint.
        Flags boundary_enabled; ///< Activation state of each named boundary.

        /// Returns an independent set of dictionaries sharing only their immutable parameter tensors.
        /// @return Work conditions whose entries can be replaced independently.
        WorkCondition copy() const
        {
            WorkCondition result;
            result.load_info = load_info.copy();
            result.ins_enabled = ins_enabled.copy();
            result.load_enabled = load_enabled.copy();
            result.constraint_enabled = constraint_enabled.copy();
            result.boundary_enabled = boundary_enabled.copy();
            return result;
        }

        /// Returns whether a named load contributes to the solve.
        /// @param[in] p_name Registered load name.
        /// @return Whether the load is enabled. Missing or unspecified flags default to enabled.
        bool is_load_enabled(const std::string &p_name) const
        {
            const auto flag = load_enabled.find(p_name);
            return flag == load_enabled.end() || flag->value().value_or(true);
        }

        /// Returns the original work condition fields for serialization.
        /// @return Activation and parameter dictionaries.
        std::map<std::string, c10::IValue> _serialize() const override
        {
            return {{"load_info", load_info}, {"ins_enabled", ins_enabled},
                    {"load_enabled", load_enabled}, {"constraint_enabled", constraint_enabled},
                    {"boundary_enabled", boundary_enabled}};
        }
    };

    /// Owns a named concrete load that can be copied into a solver analysis.
    struct RegisteredLoad
    {
        using Model = std::variant<Pressure, BodyForce, Concentrate_Force, Moment, Penalty_DoF, Spring_RP_RP,
                                   Spring_RP_Point, SingleDoFJoint, SphericalJoint, Contact, ContactSelf>;

        std::string m_name; ///< Name used by load ordering and work conditions.
        Model m_model;     ///< Concrete load in the placed assembly.

        /// Returns the load through its common interface.
        /// @return Borrowed concrete load.
        BaseLoad &object()
        {
            return std::visit([](auto &p_load) -> BaseLoad & { return p_load; }, m_model);
        }
        /// Returns the load through its read-only interface.
        /// @return Borrowed concrete load.
        const BaseLoad &object() const
        {
            return std::visit([](const auto &p_load) -> const BaseLoad & { return p_load; }, m_model);
        }
    };

    /// Owns model objects, their redundant coordinates and the independent DOF layout.
    class Assembly : public torch::CustomClassHolder
    {
        friend class BaseObj;
        friend class AssemblyAnalysis;

      public:
        /// Creates an empty assembly with independent registries for its model objects.
        Assembly() = default;

        /// Returns the live namespace for one class of model objects.
        /// @param[in] p_kind Namespace: part, instance, load, boundary, constraint or rp.
        /// @return Shared ownership of the registry and its registered definitions.
        /// @throws c10::ValueError If the namespace is unknown.
        c10::intrusive_ptr<DefinitionRegistry> registry(const std::string &p_kind) const;

        /// Resolves the namespace containing a registered object.
        /// @param[in] p_kind Explicit namespace or auto to search all placed object namespaces.
        /// @param[in] p_name Registered object name.
        /// @return Namespace accepted by registry().
        /// @throws c10::ValueError If the name is absent or ambiguous.
        std::string resolve(const std::string &p_kind, const std::string &p_name) const;

        /// Initializes redundant coordinates, model objects and the active DOF map.
        void initialize();

        /// Reinitializes the active conditions and rebuilds the DOF map while preserving RGC.
        void refresh_coordinates();

        /// Links each registered instance to its part after the model objects are restored.
        /// @throws std::out_of_range If an instance names an unregistered part.
        void link_instance_parts();

        /// Copies the initialized assembly with the current design values for an independent solve.
        /// @param[in] p_load_parameters Optional contiguous CPU float64 load values in solver order.
        ///                            Uses the active registered loads when no override is supplied.
        /// @return Assembly carrying an independent copy of the current analysis values.
        /// @throws c10::ValueError If the topology is stale or the load values are invalid.
        Assembly snapshot(const std::optional<at::Tensor> &p_load_parameters) const;

        /// Copies initialized model data for read-only use by a solver or binding.
        /// @return Assembly sharing immutable geometry and independent registered load tensors.
        Assembly analysis_copy() const;

        /// Returns the prefix sums of redundant coordinate counts.
        /// @return Block offsets in assembly order, including the final total.
        std::vector<int64_t> offsets() const
        {
            return _RGC_list_indexStart;
        }

        /// Returns the current redundant coordinate tensors.
        /// @return Tensor handles sharing each object's coordinate storage in layout order.
        std::vector<at::Tensor> coordinates() const
        {
            return _RGC;
        }

        /// Expands a reduced state into the coordinate blocks of the editable model objects.
        /// @param[in] GC Independent coordinates in solver order.
        /// @return Redundant blocks in layout order, including empty non-geometric blocks.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        std::vector<at::Tensor> _GC2RGC(const at::Tensor &GC) const;

        /// Projects redundant coordinates into the solver's independent coordinate order.
        /// @param[in] RGC Redundant coordinates in assembly layout order.
        /// @return Independent generalized coordinates in solver order.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        at::Tensor _RGC2GC(const std::vector<at::Tensor> &RGC) const;

        /// Returns the independent coordinates of the current state.
        /// @return Reduced coordinates, or an initial zero vector if only the mesh was compiled.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        at::Tensor generalized_coordinates() const;

        /// Records a solved state in the assembly's redundant coordinate blocks.
        /// @param[in] p_generalized_coordinates Independent coordinates in solver order.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        void set_generalized_coordinates(const at::Tensor &p_generalized_coordinates);

        /// Returns the retained-coordinate mask for each placed object.
        /// @return Boolean masks with the shapes and order of the redundant coordinate blocks.
        /// @throws c10::ValueError If the active reduction and redundant layout differ.
        std::vector<at::Tensor> retained_dofs() const;

        /// Collects the differentiable inputs consumed by the solver's tensor operators.
        /// @return Placed reference nodes of shape [node_count, 3] and a flat active load tensor.
        std::tuple<at::Tensor, at::Tensor> variables() const;

        /// Captures current work conditions for solver output or replay.
        /// @return Activation flags and independent copies of the registered load values.
        WorkCondition get_work_conditions() const;

        /// Restores activation flags and load values by registration name.
        /// @param[in] p_conditions Saved flags and load values to restore.
        /// @return Whether any activation flags changed and the reduction must be rebuilt.
        bool set_work_conditions(const WorkCondition &p_conditions);

        // Execution device for element integration and nodal assembly. ABI arrays remain host-owned.
        at::Device m_device{at::kCPU};
        std::shared_ptr<const PlacedMesh> m_placed_mesh; ///< Placed mesh and global table indices shared by the analysis.
        std::map<std::string, std::optional<std::vector<int>>> m_node_set_changes; ///< Replaced or deleted sets.
        std::set<std::string> m_disabled_instances; ///< Placements whose solid elements are inactive.
        /// Queries whether the solid block contributes internal energy and activates nodal DOFs.
        ///
        /// @param[in] p_block Placed element-block name.
        /// @return Whether the block belongs to an enabled instance.
        bool block_enabled(const std::string &p_block) const;
        std::map<std::string, std::vector<MaterialRegion>> m_material_overrides;
        std::vector<RegisteredLoad> m_loads;
        std::vector<std::pair<std::string, std::shared_ptr<const BaseBoundary>>> m_boundaries;
        std::vector<ReferencePoint> m_reference_points;
        std::vector<Couple> m_constraints;
        WorkCondition m_work_conditions; ///< Named state of authored objects, including inactive entries.

        /// Looks up a named node set after applying assembly edits.
        /// @param[in] p_key Qualified node-set key in the placed mesh.
        /// @return Borrowed node indices in assembly order, if the set exists.
        std::optional<std::reference_wrapper<const std::vector<int>>> node_set(const std::string &p_key) const;
        /// Resolves a node set used by a boundary or coupling.
        /// @param[in] p_instance Registered name of the placed instance.
        /// @param[in] p_node_set Local node-set name.
        /// @return Borrowed global node indices of the selected set.
        /// @throws std::invalid_argument If the instance or set does not exist.
        const std::vector<int> &require_node_set(const std::string &p_instance, const std::string &p_node_set) const;

        /// Initializes the integration objects and the independent DOF map for a solve.
        /// @param[in] p_with_tangent Whether to cache the tangent indices for each element.
        /// @return Independently owned evaluation state for this assembly.
        AssemblyAnalysis initialize_analysis(bool p_with_tangent = true) const;

        /// Assembles the reduced analytic cell forces with a differentiable coordinate map.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Differentiable reference coordinates of shape [node_count, 3].
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Reduced analytic cell forces with a differentiable coordinate map.
        at::Tensor assemble_force(const at::Tensor &p_gc, const at::Tensor &p_reference,
                                  const at::Tensor &p_loads) const;
        /// Assembles the differentiable total potential of the elements and loads.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Differentiable reference coordinates of shape [node_count, 3].
        /// @param[in] p_loads Load parameters in native assembly order.
        /// @return Scalar total potential energy.
        at::Tensor potential_energy(const at::Tensor &p_gc, const at::Tensor &p_reference,
                                    const at::Tensor &p_loads) const;
        /// Registers a load in assembly order.
        ///
        /// @param[in] p_name Registered name of the load.
        /// @param[in] p_load Concrete load moved into the assembly.
        void add_load(std::string p_name, RegisteredLoad::Model p_load);
        /// Counts the scalar parameters across registered loads.
        ///
        /// @return Number of scalar load parameters.
        size_t load_parameter_count() const;
        /// Flattens the registered load parameters in assembly order.
        ///
        /// @return Registered load parameters in assembly order.
        std::vector<double> load_parameters() const;
        /// Adds a reference point in the undeformed configuration.
        /// @param[in] p_reference Reference point in model coordinates.
        /// @return Zero-based reference point index.
        int add_reference_point(ReferencePoint p_reference);
        /// Couples a node set to an existing reference point.
        /// @param[in] p_constraint Instance, node set and reference point index.
        void add_constraint(Couple p_constraint);
        /// Invalidates source-part sharing after changing a placed element block's material.
        /// @param[in] p_block Qualified element block name.
        void invalidate_part_material(const std::string &p_block);
        /// Invalidates source-part sharing when the caller replaces independent placed nodes.
        void invalidate_part_geometry();

      private:
        /// Initializes each stage of the model in the assembly's declared order.
        class _Initializer
        {
          public:
            /// Sorts registries, links parts, assigns redundant coordinates and initializes objects.
            /// @param[in,out] assembly Editable assembly receiving its initialized state.
            static void initialize(Assembly &assembly);
            /// Resolves the part named by each instance.
            /// @param[in,out] assembly Assembly containing the parts and placements.
            static void _initialize_instance_with_part(Assembly &assembly);
            /// Resolves boundary and constraint fields for the active conditions.
            /// @param[in,out] assembly Assembly whose enabled objects are prepared.
            static void _initialize_enabled_objects(Assembly &assembly);

          private:
            /// Sorts the registries in model order.
            /// @param[in,out] assembly Assembly owning the registries.
            static void _sort_objects(Assembly &assembly);
            /// Allocates RGC fields and assigns each registered object its block index.
            /// @param[in,out] assembly Assembly receiving the coordinate layout.
            static void _initialize_RGC(Assembly &assembly);
            /// Prepares the part geometry and assigns the per-object assembly and RGC offsets.
            /// @param[in,out] assembly Assembly whose objects receive their prepared state.
            static void _initialize_objects(Assembly &assembly);
        };

        /// Orders the active constraints by their redundant-coordinate dependencies.
        /// @param[in] p_constraint_names Registered constraint names in caller order.
        /// @param[in] p_read_indices Per-constraint tensors of zero-based input DOF indices.
        /// @param[in] p_write_indices Per-constraint tensors of zero-based output DOF indices.
        /// @return Constraint names in coordinate-reconstruction order.
        /// @throws c10::ValueError If the lists differ in length, writers overlap or a cycle exists.
        static std::vector<std::string> _build_constraint_execution_plan(
            const std::vector<std::string> &p_constraint_names, at::TensorList p_read_indices,
            at::TensorList p_write_indices);

        /// Places the authored parts and initializes the assembly's active coordinate layout.
        void _initialize_placed_model();
        /// Resolves the numerical index of a reference point after the RGC layout has been assigned.
        /// @param[in] p_name Registered name of the reference point.
        /// @return Zero-based index in the ordered reference-point registry.
        int reference_index(const std::string &p_name) const;
        /// Resolves a registered load's targets in the placed assembly.
        /// @param[in,out] p_snapshot Numerical assembly receiving the concrete load.
        /// @param[in] p_name Registered load name.
        /// @param[in] p_definition Editable load with its prescribed parameters.
        void place_load(Assembly &p_snapshot, const std::string &p_name,
                        const DefinitionFields &p_definition) const;

        /// Collects placed reference nodes while retaining geometry and placement gradients.
        /// @return Tensor of shape [node_count, 3] in solver mesh order.
        at::Tensor nodes() const;

        /// Collects active load values while retaining parameter gradients.
        /// @return Flat tensor in numerical assembly order.
        at::Tensor parameters() const;

        /// Copies the current constitutive parameters into a numerical snapshot.
        /// @param[in,out] p_snapshot Snapshot whose material regions are refreshed.
        void apply_materials(Assembly &p_snapshot) const;

        /// Copies local part coordinates and rigid placements from their registered definitions.
        /// @param[in,out] p_assembly Initialized assembly receiving the shared part geometry.
        void _copy_part_placements(Assembly &p_assembly) const;

        /// Initializes a part from the local connectivity and material assignments of a placement.
        /// @param[in] p_instance_name Instance supplying the placed element tables.
        /// @param[in] p_first_node First node of the placement in the global layout.
        /// @param[in] p_nodes Reference nodes in the chosen part coordinate frame.
        /// @param[in] p_with_tangent Whether to prepare element tangent indices.
        /// @return Initialized local part, independent of the placed layout.
        std::shared_ptr<const Part> _initialize_part(const std::string &p_instance_name, int64_t p_first_node,
                                                    Tensor p_nodes, bool p_with_tangent) const;

        /// Copies one placed element block's material regions with their design gradient edges.
        /// @param[in,out] p_snapshot Snapshot that owns the copied material regions.
        /// @param[in] p_block_key Element block key in the placed mesh.
        /// @param[in] p_element_block Editable block owning its material assignments.
        static void apply_block_materials(Assembly &p_snapshot, const std::string &p_block_key,
                                          const DefinitionFields &p_element_block);

        /// Computes an instance's current reference node positions.
        /// @param[in] p_instance Editable instance supplying rotation and translation.
        /// @param[in] p_part Editable part supplying positions in its local coordinate system.
        /// @return Tensor of shape [node_count, 3] in assembly coordinates with its autograd edges.
        static at::Tensor instance_coordinates(const DefinitionFields &p_instance,
                                              const DefinitionFields &p_part);

        /// Adds validated local indices to the mesh builder for one placed instance.
        /// @param[in,out] p_mesh_builder Builder receiving the local index table.
        /// @param[in] p_instance_index Zero-based instance index in mesh order.
        /// @param[in] p_table_name Local name of the registered table.
        /// @param[in] p_cell_type Element or face type, empty for a node set.
        /// @param[in] p_node_indices Zero-based local node indices, with one row per cell for connectivity.
        /// @throws c10::ValueError If indices are outside the native range or connectivity has the wrong width.
        static void add_mesh_table(MeshBuilder &p_mesh_builder, size_t p_instance_index,
                                   const std::string &p_table_name, const std::string &p_cell_type,
                                   const at::Tensor &p_node_indices);

        /// Checks an object's activation flag.
        /// @param[in] p_object Editable definition with an optional activation flag.
        /// @return Whether the object participates in the current analysis.
        static bool is_enabled(const DefinitionFields &p_object);

        /// Converts scalar, tuple or list fields to a uniform index vector.
        /// @param[in] p_selection Stored dimensions or selected axes.
        /// @return Indices in the order supplied by the model object.
        static std::vector<int64_t> index_values(const c10::IValue &p_selection);

        c10::intrusive_ptr<DefinitionRegistry> _parts = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> _instances = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> _loads = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> _boundarys = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> _constraints = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> _reference_points = c10::make_intrusive<DefinitionRegistry>();

        std::vector<int64_t> _RGC_list_indexStart;         ///< Prefix sums of redundant coordinate counts.
        std::vector<at::Tensor> _RGC; ///< Redundant coordinate blocks in assembly layout order.
        std::vector<std::vector<int64_t>> _RGC_size; ///< Shape required by each redundant block.
        std::vector<at::Tensor> _RGC_remain_index; ///< Independent-component masks in RGC order.
        at::Tensor _RGC_remain_index_flatten; ///< Flat indices of the independent components.
        std::vector<int64_t> _GC_list_indexStart; ///< Prefix sums of retained coordinates per block.
        std::vector<std::string> _constraints_forward; ///< Active constraints in reconstruction order.
        std::vector<std::string> _boundarys_enabled; ///< Active boundary conditions applied after constraints.
        std::map<std::string, Tensor> m_part_nodes; ///< Local reference coordinates by authored part name.
        std::map<std::string, Instance> m_placed_instances; ///< Authored rigid placements by instance name.
        std::shared_ptr<const ReducedCoordinates> m_reduction; ///< Active coordinate map of the compiled topology.
    };
} // namespace torchfea

namespace torchfea
{
    /// Stores the expanded state and the derivatives of the full RGC coordinate map.
    struct Kinematics
    {
        Tensor m_position;
        Tensor m_rgc; ///< Nodal displacements followed by reference-point translations and rotations.
        Sparse m_jacobian;
        // Per RP and rotation component pair: second derivative of the rotation.
        using RotationHessian = std::array<Eigen::Matrix3d, 9>;
        std::vector<RotationHessian> m_rotation_hessians;
    };

    class ReducedCoordinates
    {
        friend class AssemblyAnalysis;
        std::shared_ptr<const PlacedMesh> m_placed_mesh;
        std::vector<ReferencePoint> m_reference_points;
        std::vector<int> m_owner, m_fixed, m_dof;
        std::vector<int64_t> m_rgc_remain;
        Tensor m_rgc_remain_index, m_fixed_coupled_dofs;
        std::vector<Tensor> m_coupled_nodes, m_centers;

        /// Allocates the redundant coordinates of the placed mesh and reference points.
        /// @param[in] p_part Shared placed mesh whose nodes own Cartesian coordinates.
        /// @param[in] p_references Reference points owning translation and rotation coordinates.
        ReducedCoordinates(std::shared_ptr<const PlacedMesh> p_part, const std::vector<ReferencePoint> &p_references);
        /// Resolves active objects and builds the gather and scatter maps for the independent DOFs.
        /// @param[in] p_assembly Assembly whose objects have been initialized.
        void define_required_dofs(const Assembly &p_assembly);
        /// Expands independent coordinates into the full coordinate vector.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @return Full coordinate vector, including constrained components.
        Tensor expanded(const Tensor &p_gc) const;

      public:
        /// Counts the independent generalized coordinates.
        /// @return Number of free degrees of freedom.
        int size() const;
        /// Builds the index map from full to independent coordinates.
        ///
        /// @return Index map from full to independent coordinates.
        Tensor full_to_reduced() const
        {
            return at::tensor(m_dof, at::kLong);
        }
        /// Counts the redundant DOFs, including constrained and inactive coordinates.
        /// @return Full RGC vector length.
        size_t redundant_size() const { return m_dof.size(); }
        /// Indexes free nodes and coupled nodes in the assembly.
        /// @param[in] p_model Assembly from which the coordinate layout is built.
        explicit ReducedCoordinates(const Assembly &p_model);
        /// Maps the reduced state to nodal positions.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @param[in] p_derivatives Requests the tangent and kinematic derivatives.
        /// @return Nodal positions and requested derivatives.
        Kinematics evaluate(const Vector &p_generalized_coordinates, bool p_derivatives) const;
        /// Expands the state and applies its constraints on the tensor graph.
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Cartesian reference nodes in mesh order.
        /// @return Flat redundant displacements and rotations after applying constraints.
        Tensor redundant_vector(const Tensor &p_gc, const Tensor &p_reference) const;
        /// Expands generalized coordinates using tensor operations that retain shape and state derivatives.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @return Cartesian nodal displacement in mesh order.
        Tensor displacement(const Tensor &p_gc, const Tensor &p_reference) const;
        /// Reconstructs the individual redundant coordinate fields.
        ///
        /// @param[in] p_gc Independent generalized coordinates.
        /// @param[in] p_reference Index of the reference point in assembly order.
        /// @return Individual redundant coordinate fields.
        std::vector<Tensor> redundant(const Tensor &p_gc, const Tensor &p_reference) const;
        /// Gathers the independent components of the redundant fields.
        ///
        /// @param[in] p_fields Fields.
        /// @return Independent components of the redundant fields.
        Tensor reduced(at::TensorList p_fields) const;
        /// Contracts nodal forces with the second derivative of the rigid motion.
        /// @param[in] p_kinematics Current coordinate map and its rotational curvature.
        /// @param[in] p_force Residual in full RGC order.
        /// @return Geometric stiffness contribution in reduced coordinates.
        Sparse curvature(const Kinematics &p_kinematics, Eigen::Ref<const Vector> p_force) const;
    };

} // namespace torchfea

namespace torchfea
{
    /// Stores the assembled potential and its requested derivatives.
    struct Evaluation
    {
        double m_energy = 0;
        Vector m_residual;
        Sparse m_tangent;
    };

    /// Sums instance and load contributions in the full RGC layout and applies the constraint reduction.
    class AssemblyAnalysis
    {
        friend class Assembly;

        ReducedCoordinates m_coordinates;
        at::Device m_device;
        Tensor m_reference, m_device_reference;
        std::vector<Instance> _instances_enabled;
        std::vector<RegisteredLoad> _loads_enabled;
        std::map<std::string, int64_t> m_instance_indices; ///< Registered instance name to block index.
        std::vector<std::vector<int64_t>> _RGC_size; ///< Coordinate shape of each instance and reference point.
        std::vector<int64_t> _RGC_list_indexStart{0}; ///< Prefix offsets of the redundant coordinate fields.
        WorkCondition m_work_conditions;

        /// Views a flat redundant state as one field per placed object.
        /// @param[in] RGC_flat Flat redundant displacements and rotations.
        /// @return Shared views in assembly order.
        std::vector<Tensor> _RGC_fields(const Tensor &RGC_flat) const;
        /// Sums the structural and load contributions to the total potential.
        /// @param[in] RGC Redundant coordinates in assembly order.
        /// @return Internal strain energy minus the work of the loads.
        Tensor _total_Potential_Energy(at::TensorList RGC) const;

        /// Appends COO tangent entries in the full RGC layout.
        /// @param[in] K_indices Index pairs of shape [2, nonzeros].
        /// @param[in] K_values Tangent values in matching order.
        /// @param[in] p_weight Weight of this contribution to the total potential.
        /// @param[in,out] p_entries Triplets accumulated for all contributions.
        void append_tangent(const Tensor &K_indices, const Tensor &K_values, double p_weight,
                            std::vector<Triplet> &p_entries) const;

        /// Sums instance and load potentials on the differentiable assembly state.
        /// @param[in] GC Independent generalized coordinates.
        /// @return Scalar total potential energy.
        Tensor potential_energy(const Tensor &GC) const;

        /// Allocates RGC, initializes instances and loads, and determines the retained DOFs.
        /// @param[in] p_assembly Assembly providing the execution device and load values.
        /// @param[in] p_reference Undeformed coordinates in mesh order.
        /// @param[in] p_load_parameters Differentiable load values in assembly order, or an undefined tensor
        ///                              to use the prescribed values.
        /// @param[in] p_with_tangent Whether the analysis evaluates tangent stiffness.
        AssemblyAnalysis(const Assembly &p_assembly, Tensor p_reference, const Tensor &p_load_parameters,
                         bool p_with_tangent);

      public:
        /// Returns the placed mesh used to initialize this analysis.
        /// @return Borrowed placed mesh in assembly node order.
        const PlacedMesh &placed_mesh() const { return *m_coordinates.m_placed_mesh; }
        /// Returns the current reference coordinates on the execution device.
        /// @return Borrowed reference mesh retaining geometry derivatives.
        const Tensor &reference_nodes() const { return m_device_reference; }
        /// Returns the redundant coordinate block of a placed instance.
        /// @param[in] instance_name Registered instance name.
        /// @return Zero-based block index.
        int64_t instance_RGC_index(const std::string &instance_name) const { return m_instance_indices.at(instance_name); }
        /// Returns the redundant coordinate block of a reference point.
        /// @param[in] rp_index Index of the point among the registered reference points.
        /// @return Zero-based block index after the instances.
        int64_t reference_point_RGC_index(int64_t rp_index) const { return m_instance_indices.size() + rp_index; }
        /// Returns the first flattened coordinate of a redundant block.
        /// @param[in] RGC_index Index of the block in assembly order.
        /// @return Offset in the full redundant layout.
        int64_t index_start(int64_t RGC_index) const { return _RGC_list_indexStart.at(RGC_index); }
        /// Returns the reference points in RGC order.
        /// @return Borrowed reference-point definitions.
        std::span<const ReferencePoint> reference_points() const { return m_coordinates.m_reference_points; }
        /// Counts coordinates in the reduced potential.
        /// @return Reduced dimension.
        int size() const;
        /// Returns the device used to integrate and assemble the nodal equations.
        ///
        /// @return Device used to integrate and assemble the nodal equations.
        at::Device device() const { return m_device; }
        /// Returns the load values captured at initialization.
        const WorkCondition &work_conditions() const { return m_work_conditions; }
        /// Scales the applied loads for a continuation increment.
        ///
        /// @param[in] factor Fraction of the prescribed load reached by the solve.
        void set_load_factor(double factor);

        /// Assembles the total potential and requested derivatives.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @param[in] p_derivatives Requests the tangent and kinematic derivatives.
        /// @return Energy and requested reduced equilibrium operators.
        Evaluation evaluate(const Vector &p_generalized_coordinates, bool p_derivatives);
        /// Assembles differentiable reduced forces using the initialized cell and coordinate data.
        /// @param[in] GC Independent generalized coordinates on the autograd graph.
        /// @return Reduced residual retaining derivatives through the kinematic map.
        Tensor assemble_force(const Tensor &GC) const;
        /// Expands generalized coordinates to the nodal displacement field.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @return Cartesian displacements in node order.
        Tensor displacement(const Vector &p_generalized_coordinates) const;
    };
} // namespace torchfea
