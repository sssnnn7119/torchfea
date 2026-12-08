#pragma once
#include "bindings/definition_fields.h"
#include "model/boundarys/base.h"
#include "model/constraints/couple.h"
#include "model/loads/base.h"
#include "model/part.h"
#include "model/reference_points.h"
#include "interfaces.h"
#include <ATen/core/Tensor.h>
#include <functional>
#include <memory>
#include <optional>
#include <set>

#include <array>
namespace torchfea
{
    class MeshBuilder;
    struct PlacedMesh;

    /// Captures the active objects and named load parameters of an equilibrium.
    struct WorkCondition : Serializable
    {
        NamedTensors m_load_info; ///< Parameter tensor for each named load in registration order.
        Flags m_ins_enabled; ///< Activation state of each named instance.
        Flags m_load_enabled; ///< Activation state of each named load.
        Flags m_constraint_enabled; ///< Activation state of each named constraint.
        Flags m_boundary_enabled; ///< Activation state of each named boundary.

        /// Returns whether a named load contributes to the solve.
        /// @param[in] p_name Registered load name.
        /// @return Whether the load is enabled. Missing flags default to enabled.
        bool is_load_enabled(const std::string &p_name) const
        {
            const auto flag = this->m_load_enabled.find(p_name);
            return flag == this->m_load_enabled.end() || flag->second;
        }

        /// Returns the original work condition fields for serialization.
        /// @return Activation and parameter dictionaries.
        Fields _serialize() const override
        {
            return {{"load_info", this->m_load_info}, {"ins_enabled", this->m_ins_enabled},
                    {"load_enabled", this->m_load_enabled}, {"constraint_enabled", this->m_constraint_enabled},
                    {"boundary_enabled", this->m_boundary_enabled}};
        }
    };

    /// Owns model objects, their redundant coordinates and the independent DOF layout.
    class Assembly : public torch::CustomClassHolder, public Serializable
    {
        friend class BaseObj;

      public:
        /// Returns the registered model objects in the reference assembly namespaces.
        Fields _serialize() const override;

        // Execution device for element integration and nodal assembly. ABI arrays remain host-owned.
        at::Device m_device{at::kCPU};
        std::shared_ptr<const PlacedMesh> m_placed_mesh; ///< Placed mesh and global table indices shared by the analysis.
        std::map<std::string, std::optional<std::vector<int>>> m_node_set_changes; ///< Replaced or deleted sets.
        std::set<std::string> m_disabled_instances; ///< Placements whose solid elements are inactive.
        std::map<std::string, std::vector<MaterialRegion>> m_material_overrides;
        std::vector<std::pair<std::string, std::shared_ptr<const BaseLoad>>> m_placed_loads; ///< Named loads in registration order.
        std::vector<std::pair<std::string, std::shared_ptr<BaseBoundary>>> m_boundaries;
        std::vector<ReferencePoint> m_placed_reference_points;
        std::vector<Couple> m_placed_constraints;
        WorkCondition m_work_conditions; ///< Named state of authored objects, including inactive entries.

        /// Creates an empty assembly with independent registries for its model objects.
        Assembly() = default;

        /// @return Shared registry of editable parts.
        c10::intrusive_ptr<DefinitionRegistry> get_parts() const { return this->m_parts; }
        /// @return Shared registry of editable instances.
        c10::intrusive_ptr<DefinitionRegistry> get_instances() const { return this->m_instances; }
        /// @return Shared registry of editable loads.
        c10::intrusive_ptr<DefinitionRegistry> get_loads() const { return this->m_loads; }
        /// @return Shared registry of editable boundary conditions.
        c10::intrusive_ptr<DefinitionRegistry> get_boundaries() const { return this->m_boundarys; }
        /// @return Shared registry of editable constraints.
        c10::intrusive_ptr<DefinitionRegistry> get_constraints() const { return this->m_constraints; }
        /// @return Shared registry of editable reference points.
        c10::intrusive_ptr<DefinitionRegistry> get_reference_points() const { return this->m_reference_points; }

        /// Resolves the namespace containing a registered object.
        /// @param[in] p_kind Explicit namespace or auto to search all placed object namespaces.
        /// @param[in] p_name Registered object name.
        /// @return Namespace containing the registered object.
        /// @throws c10::ValueError If the name is absent or ambiguous.
        std::string resolve(const std::string &p_kind, const std::string &p_name) const;

        /// Initializes the registered model objects, coordinates and integration data.
        void initialize();
        /// Reinitializes the active conditions and their integration data while preserving RGC.
        void refresh_coordinates();

        /// Links each registered instance to its part after the model objects are restored.
        /// @throws std::out_of_range If an instance names an unregistered part.
        void link_instance_parts();
        /// Prepares the coordinates and integration data of a mesh supplied without editable definitions.
        /// @param[in] p_with_tangent Whether to cache element tangent indices.
        void initialize_placed_mesh(bool p_with_tangent = true);

        /// Copies the initialized assembly with the current design values for an independent solve.
        /// @param[in] p_load_parameters Optional contiguous CPU float64 load values in solver order.
        ///                            Uses the active registered loads when no override is supplied.
        /// @return Assembly carrying an independent copy of the current analysis values.
        /// @throws c10::ValueError If the topology is stale or the load values are invalid.
        Assembly snapshot(const std::optional<at::Tensor> &p_load_parameters) const;

        /// Copies initialized model data for read-only use by a solver or binding.
        /// @return Assembly sharing immutable geometry and independent registered load tensors.
        Assembly analysis_copy() const;
        /// Collects the differentiable inputs consumed by the solver's tensor operators.
        /// @return Placed reference nodes of shape [node_count, 3] and a flat active load tensor.
        std::tuple<at::Tensor, at::Tensor> variables() const;

        /// Returns the prefix sums of redundant coordinate counts.
        /// @return Block offsets in assembly order, including the final total.
        std::vector<int64_t> offsets() const
        {
            return this->m_RGC_list_indexStart;
        }

        /// Returns the current redundant coordinate tensors.
        /// @return Tensor handles sharing each object's coordinate storage in layout order.
        std::vector<at::Tensor> coordinates() const
        {
            return this->m_RGC;
        }
        /// Returns the independent coordinates of the current state.
        /// @return Reduced coordinates, or an initial zero vector if only the mesh was compiled.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        at::Tensor generalized_coordinates() const;

        /// Records a solved state in the assembly's redundant coordinate blocks.
        /// @param[in] p_generalized_coordinates Independent coordinates in solver order.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        void set_generalized_coordinates(const at::Tensor &p_generalized_coordinates);
        /// Expands a reduced state into the coordinate blocks of the editable model objects.
        /// @param[in] p_GC Independent coordinates in solver order.
        /// @return Redundant blocks in layout order, including empty non-geometric blocks.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        std::vector<at::Tensor> _GC2RGC(const at::Tensor &p_GC) const;

        /// Projects redundant coordinates into the solver's independent coordinate order.
        /// @param[in] p_RGC Redundant coordinates in assembly layout order.
        /// @return Independent generalized coordinates in solver order.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        at::Tensor _RGC2GC(const std::vector<at::Tensor> &p_RGC) const;
        /// Builds the retained coordinate masks and prefix sums for the initialized objects.
        void define_required_DoFs();

        /// Returns the retained-coordinate mask for each placed object.
        /// @return Boolean masks with the shapes and order of the redundant coordinate blocks.
        /// @throws c10::ValueError If the active reduction and redundant layout differ.
        std::vector<at::Tensor> retained_dofs() const;
        /// Maps flattened RGC indices to reduced indices, using -1 for eliminated entries.
        /// @return Full-to-reduced coordinate map on the CPU.
        const Tensor &full_to_reduced() const { return this->m_RGC_to_GC; }
        /// Counts coordinates in the reduced potential.
        /// @return Reduced dimension.
        int size() const;
        /// Returns the redundant coordinate block of a placed instance.
        /// @param[in] p_instance_name Registered instance name.
        /// @return Zero-based block index.
        int64_t instance_RGC_index(const std::string &p_instance_name) const;
        /// Returns the redundant coordinate block of a reference point.
        /// @param[in] p_rp_index Index of the point among the registered reference points.
        /// @return Zero-based block index after the instances.
        int64_t reference_point_RGC_index(int64_t p_rp_index) const;
        /// Returns the first flattened coordinate of a redundant block.
        /// @param[in] p_RGC_index Index of the block in assembly order.
        /// @return Offset in the full redundant layout.
        int64_t index_start(int64_t p_RGC_index) const { return this->m_RGC_list_indexStart.at(p_RGC_index); }

        /// Returns the placed mesh used to initialize this analysis.
        /// @return Borrowed placed mesh in assembly node order.
        const PlacedMesh &placed_mesh() const { return *this->m_placed_mesh; }
        /// @return Undeformed placed nodes, including their geometry graph when available.
        Tensor placed_nodes() const;
        /// Replaces the coordinates of a numerical mesh whose nodes are supplied independently.
        /// @param[in] p_nodes Undeformed CPU coordinates in mesh order.
        void set_placed_nodes(Tensor p_nodes);
        /// Returns the current reference coordinates on the execution device.
        /// @return Borrowed reference mesh retaining geometry derivatives.
        const Tensor &reference_nodes() const { return this->m_device_reference; }
        /// Returns the reference points in RGC order.
        /// @return Borrowed reference-point definitions.
        std::span<const ReferencePoint> reference_points() const { return this->m_placed_reference_points; }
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
        /// Queries whether the solid block contributes internal energy and activates nodal DOFs.
        ///
        /// @param[in] p_block Placed element-block name.
        /// @return Whether the block belongs to an enabled instance.
        bool block_enabled(const std::string &p_block) const;
        /// Invalidates source-part sharing after changing a placed element block's material.
        /// @param[in] p_block Qualified element block name.
        void invalidate_part_material(const std::string &p_block);
        /// Invalidates source-part sharing when the caller replaces independent placed nodes.
        void invalidate_part_geometry();

        /// Adds a reference point in the undeformed configuration.
        /// @param[in] p_reference Reference point in model coordinates.
        /// @return Zero-based reference point index.
        int add_reference_point(ReferencePoint p_reference);
        /// Couples a node set to an existing reference point.
        /// @param[in] p_constraint Instance, node set and reference point index.
        void add_constraint(Couple p_constraint);
        /// Registers a load in assembly order.
        ///
        /// @param[in] p_name Registered name of the load.
        /// @param[in] p_load Concrete load moved into the assembly.
        void add_load(std::string p_name, std::shared_ptr<const BaseLoad> p_load);

        /// Captures current work conditions for solver output or replay.
        /// @return Activation flags and independent copies of the registered load values.
        WorkCondition get_work_conditions() const;

        /// Restores activation flags and load values by registration name.
        /// @param[in] p_conditions Saved flags and load values to restore.
        /// @return Whether any activation flags changed and the reduction must be rebuilt.
        bool set_work_conditions(const WorkCondition &p_conditions);
        /// Returns the load values captured at initialization.
        const WorkCondition &work_conditions() const { return this->m_work_conditions; }
        /// Scales the applied loads for a continuation increment.
        ///
        /// @param[in] p_factor Fraction of the prescribed load reached by the solve.
        void set_load_factor(double p_factor);
        /// Counts the scalar parameters across registered loads.
        ///
        /// @return Number of scalar load parameters.
        size_t load_parameter_count() const;
        /// Flattens the registered load parameters in assembly order.
        ///
        /// @return Registered load parameters in assembly order.
        std::vector<double> load_parameters() const;
        /// Assigns parameter views to the registered numerical loads in assembly order.
        /// @param[in] p_parameters Flat CPU load tensor, including its design graph when available.
        void set_load_parameters(const Tensor &p_parameters);
        /// Replaces one registered load's prescribed parameters.
        /// @param[in] p_index Load index in registration order.
        /// @param[in] p_parameters Parameter vector on the CPU.
        void set_load_parameters(size_t p_index, Tensor p_parameters);

        /// Assembles the differentiable total potential of the elements and loads.
        /// @param[in] p_GC Independent generalized coordinates.
        /// @param[in] p_RGC Optional full state at which to evaluate the potential.
        /// @return Scalar total potential energy.
        Tensor potential_energy(const Tensor &p_GC, const Tensor &p_RGC = {}) const;
        /// Assembles differentiable reduced forces using the initialized cell and coordinate data.
        /// @param[in] p_GC Independent generalized coordinates on the autograd graph.
        /// @param[in] p_RGC Optional full state at which to evaluate the forces.
        /// @return Reduced residual retaining derivatives through the kinematic map.
        Tensor assemble_force(const Tensor &p_GC, const Tensor &p_RGC = {}) const;
        /// Assembles the reduced residual and sparse tangent.
        /// @param[in] p_GC Independent coordinates.
        /// @param[in] p_RGC Optional full state in assembly order.
        /// @return Reduced residual and COO tangent indices and values on the assembly device.
        std::tuple<Tensor, Tensor, Tensor> assemble_Stiffness_Matrix(const Tensor &p_GC, const Tensor &p_RGC = {}) const;
        /// Expands generalized coordinates to the nodal displacement field.
        /// @param[in] p_generalized_coordinates Reduced translations and reference-point rotations.
        /// @return Cartesian displacements in node order.
        Tensor displacement(const Tensor &p_generalized_coordinates) const;

      private:
        c10::intrusive_ptr<DefinitionRegistry> m_parts = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_instances = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_loads = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_boundarys = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_constraints = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_reference_points = c10::make_intrusive<DefinitionRegistry>();

        std::vector<int64_t> m_RGC_list_indexStart;         ///< Prefix sums of redundant coordinate counts.
        std::vector<at::Tensor> m_RGC; ///< Redundant coordinate blocks in assembly layout order.
        std::vector<std::vector<int64_t>> m_RGC_size; ///< Shape required by each redundant block.
        std::vector<at::Tensor> m_RGC_remain_index; ///< Independent-component masks in RGC order.
        at::Tensor m_RGC_remain_index_flatten; ///< Boolean mask of the independent components.
        std::vector<int64_t> m_GC_list_indexStart; ///< Prefix sums of retained coordinates per block.
        std::vector<std::string> m_constraints_forward; ///< Active constraints in reconstruction order.
        std::vector<std::string> m_boundarys_enabled; ///< Active boundary conditions applied after constraints.
        std::map<std::string, Tensor> m_part_nodes; ///< Local reference coordinates by authored part name.
        std::map<std::string, Instance> m_placed_instances; ///< Authored rigid placements by instance name.
        Tensor m_RGC_to_GC; ///< Reduced index of every full coordinate, with -1 for eliminated components.
        Tensor m_GC; ///< Independent generalized coordinates of the current state.
        Tensor m_placed_nodes; ///< Undeformed placed nodes retaining the part and placement graphs.
        Tensor m_device_reference; ///< Reference nodes on the integration device.
        std::vector<Instance> m_instances_enabled; ///< Enabled placements with initialized part data.
        std::vector<std::shared_ptr<BaseLoad>> m_loads_enabled; ///< Initialized loads with per-solve working parameters.

        /// Initializes enabled boundaries and orders constraints by their RGC dependencies.
        void _initialize_enabled_objects();
        /// Checks an object's activation flag.
        /// @param[in] p_object Editable definition with an optional activation flag.
        /// @return Whether the object participates in the current analysis.
        static bool is_enabled(const DefinitionFields &p_object);
        /// Orders the active constraints by their redundant-coordinate dependencies.
        /// @param[in] p_constraint_names Registered constraint names in caller order.
        /// @param[in] p_read_indices Per-constraint tensors of zero-based input DOF indices.
        /// @param[in] p_write_indices Per-constraint tensors of zero-based output DOF indices.
        /// @return Constraint names in coordinate-reconstruction order.
        /// @throws c10::ValueError If the lists differ in length, writers overlap or a cycle exists.
        static std::vector<std::string> _build_constraint_execution_plan(
            const std::vector<std::string> &p_constraint_names, at::TensorList p_read_indices,
            at::TensorList p_write_indices);

        /// Places the authored parts and registers enabled conditions and loads.
        void _initialize_placed_model();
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
        /// Copies local part coordinates and rigid placements from their registered definitions.
        /// @param[in,out] p_assembly Initialized assembly receiving the shared part geometry.
        void _copy_part_placements(Assembly &p_assembly) const;
        /// Copies the current constitutive parameters into a numerical snapshot.
        /// @param[in,out] p_snapshot Snapshot whose material regions are refreshed.
        void apply_materials(Assembly &p_snapshot) const;
        /// Copies one placed element block's material regions with their design gradient edges.
        /// @param[in,out] p_snapshot Snapshot that owns the copied material regions.
        /// @param[in] p_block_key Element block key in the placed mesh.
        /// @param[in] p_element_block Editable block owning its material assignments.
        static void apply_block_materials(Assembly &p_snapshot, const std::string &p_block_key,
                                          const DefinitionFields &p_element_block);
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

        /// Prepares the enabled instances and loads after the mesh is placed.
        /// @param[in] p_with_tangent Whether to cache element tangent indices.
        void _initialize_evaluation(bool p_with_tangent);
        /// Initializes a part from the local connectivity and material assignments of a placement.
        /// @param[in] p_instance_name Instance supplying the placed element tables.
        /// @param[in] p_first_node First node of the placement in the global layout.
        /// @param[in] p_nodes Reference nodes in the chosen part coordinate frame.
        /// @param[in] p_with_tangent Whether to prepare element tangent indices.
        /// @return Initialized local part, independent of the placed layout.
        std::shared_ptr<const Part> _initialize_part(const std::string &p_instance_name, int64_t p_first_node,
                                                    Tensor p_nodes, bool p_with_tangent) const;

        /// Collects placed reference nodes while retaining geometry and placement gradients.
        /// @return Tensor of shape [node_count, 3] in solver mesh order.
        at::Tensor nodes() const;

        /// Collects active load values while retaining parameter gradients.
        /// @return Flat tensor in numerical assembly order.
        at::Tensor parameters() const;

        /// Views a flat redundant state as one field per placed object.
        /// @param[in] p_RGC_flat Flat redundant displacements and rotations.
        /// @return Shared views in assembly order.
        std::vector<Tensor> _RGC_fields(const Tensor &p_RGC_flat) const;
        /// Assembles element and load contributions in the full redundant coordinate layout.
        /// @param[in] p_RGC Redundant coordinate blocks in assembly order.
        /// @param[in] p_if_onlyforce Skips tangent evaluation when requested.
        /// @return Full residual and optional COO tangent entries.
        std::tuple<Tensor, Tensor, Tensor> _assemble_generalized_Matrix(at::TensorList p_RGC,
                                                                       bool p_if_onlyforce) const;
        /// Applies constraints in reverse order and selects the retained coordinates.
        /// @param[in] p_RGC Redundant coordinate blocks in assembly order.
        /// @param[in] p_R Assembled full residual.
        /// @param[in] p_K_indices Full tangent COO indices, if requested.
        /// @param[in] p_K_values Full tangent values in index order, if requested.
        /// @return Reduced residual and optional COO tangent indices and values.
        std::tuple<Tensor, Tensor, Tensor> _assemble_reduced_Matrix(at::TensorList p_RGC, Tensor p_R,
                                                                   Tensor p_K_indices, Tensor p_K_values) const;

        /// Sums the structural and load contributions to the total potential.
        /// @param[in] p_RGC Redundant coordinates in assembly order.
        /// @return Internal strain energy minus the work of the loads.
        Tensor _total_Potential_Energy(at::TensorList p_RGC) const;
    };
} // namespace torchfea
