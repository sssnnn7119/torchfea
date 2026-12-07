#pragma once
#include "model/definition_fields.h"

namespace torchfea
{
    class AssemblySnapshot;
    class MeshBuilder;
    class ReducedCoordinates;

    /// Owns the editable model objects, their redundant coordinates and the compiled reduction.
    class Assembly : public torch::CustomClassHolder
    {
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
        /// @return Handle owning the compiled snapshot, released by release_tensor_assembly().
        int64_t initialize();

        /// Reinitializes the active conditions and rebuilds the DOF map after a work condition change.
        /// @return Compiled snapshot handle owned by the caller. Preserves the redundant coordinate state.
        int64_t refresh_coordinates();

        /// Links each registered instance to its part after the model objects are restored.
        /// @throws std::out_of_range If an instance names an unregistered part.
        void link_instance_parts();

        /// Freezes the compiled topology and live design values for an independent solve.
        /// @param[in] p_load_parameters Optional contiguous CPU float64 load values in solver order.
        ///                            Uses the active registered loads when no override is supplied.
        /// @return Handle owning the new snapshot, released by release_tensor_assembly().
        /// @throws c10::ValueError If the topology is stale or the load values are invalid.
        int64_t snapshot(const std::optional<at::Tensor> &p_load_parameters) const;

        /// Returns the prefix sums of redundant coordinate counts.
        /// @return Block offsets in assembly order, including the final total.
        std::vector<int64_t> offsets() const
        {
            return m_offsets;
        }

        /// Returns the current redundant coordinate tensors.
        /// @return Tensor handles sharing each object's coordinate storage in layout order.
        std::vector<at::Tensor> coordinates() const
        {
            return m_coordinates;
        }

        /// Expands a reduced state into the coordinate blocks of the editable model objects.
        /// @param[in] p_generalized_coordinates Independent coordinates in solver order.
        /// @return Redundant blocks in layout order, including empty non-geometric blocks.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        std::vector<at::Tensor> expand(const at::Tensor &p_generalized_coordinates) const;

        /// Projects redundant coordinates into the solver's independent coordinate order.
        /// @param[in] p_coordinate_blocks Redundant coordinates in assembly layout order.
        /// @return Independent generalized coordinates in solver order.
        /// @throws c10::ValueError If the coordinate reduction has not been initialized.
        at::Tensor reduce(const std::vector<at::Tensor> &p_coordinate_blocks) const;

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

        using Flags = c10::Dict<std::string, std::optional<bool>>;
        using LoadValues = c10::Dict<std::string, at::Tensor>;
        /// Stores instance, load, constraint and boundary flags followed by load values.
        using WorkCondition = std::tuple<Flags, Flags, Flags, Flags, LoadValues>;

        /// Captures current work conditions for solver output or replay.
        /// @return Activation flags and independent copies of the registered load values.
        WorkCondition work_conditions() const;

        /// Restores activation flags and load values by registration name.
        /// @param[in] p_conditions Saved flags and load values to restore.
        /// @return Whether any activation flags changed and the reduction must be rebuilt.
        bool set_work_conditions(const WorkCondition &p_conditions);

      private:
        /// Allocates redundant coordinate blocks and assigns their offsets before object initialization.
        void allocate_layout();

        /// Initializes enabled loads, constraints and boundaries and checks constraint dependencies.
        void initialize_active_objects() const;

        /// Validates the dependencies of the active constraints in the redundant coordinate layout.
        /// @param[in] p_constraint_names Registered constraint names in caller order.
        /// @param[in] p_read_indices Per-constraint tensors of zero-based input DOF indices.
        /// @param[in] p_write_indices Per-constraint tensors of zero-based output DOF indices.
        /// @throws c10::ValueError If the lists differ in length, writers overlap or a cycle exists.
        static void validate_constraint_dependencies(const std::vector<std::string> &p_constraint_names,
                                                     at::TensorList p_read_indices,
                                                     at::TensorList p_write_indices);

        /// Builds the placed mesh and publishes its active coordinate reduction.
        /// @return Compiled snapshot handle released by release_tensor_assembly().
        int64_t compile();
        /// Resolves the numerical index of a reference point after the RGC layout has been assigned.
        /// @param[in] p_name Registered name of the reference point.
        /// @return Zero-based index in the ordered reference-point registry.
        int reference_index(const std::string &p_name) const;
        /// Resolves a registered load's targets in the placed assembly.
        /// @param[in,out] p_snapshot Numerical assembly receiving the concrete load.
        /// @param[in] p_name Registered load name.
        /// @param[in] p_definition Editable load with its prescribed parameters.
        void place_load(AssemblySnapshot &p_snapshot, const std::string &p_name,
                        const DefinitionFields &p_definition) const;

        /// Collects placed reference nodes while retaining geometry and placement gradients.
        /// @return Tensor of shape [node_count, 3] in solver mesh order.
        at::Tensor nodes() const;

        /// Collects active load values while retaining parameter gradients.
        /// @return Flat tensor in numerical assembly order.
        at::Tensor parameters() const;

        /// Copies the current constitutive parameters into a numerical snapshot.
        /// @param[in,out] p_snapshot Snapshot whose material regions are refreshed.
        void apply_materials(AssemblySnapshot &p_snapshot) const;

        /// Copies one placed element block's material regions with their design gradient edges.
        /// @param[in,out] p_snapshot Snapshot that owns the copied material regions.
        /// @param[in] p_block_key Element block key in the placed mesh.
        /// @param[in] p_element_block Editable block owning its material assignments.
        static void apply_block_materials(AssemblySnapshot &p_snapshot, const std::string &p_block_key,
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

        c10::intrusive_ptr<DefinitionRegistry> m_parts = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_instances = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_loads = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_boundaries = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_constraints = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_reference_points = c10::make_intrusive<DefinitionRegistry>();

        std::vector<int64_t> m_offsets;         ///< Prefix sums of redundant coordinate counts.
        std::vector<at::Tensor> m_coordinates; ///< Redundant coordinate blocks in assembly layout order.
        std::shared_ptr<const AssemblySnapshot> m_snapshot; ///< Compiled topology used to create solver snapshots.
        std::shared_ptr<const ReducedCoordinates> m_reduction; ///< Active coordinate map of the compiled topology.
    };
} // namespace torchfea
