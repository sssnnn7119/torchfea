#pragma once

#include "bindings/definition_members.h"
#include <bitset>
#include <map>
#include <memory>
#include <mutex>

namespace torchfea
{
    class BaseBoundary;
    struct Couple;
    class DefinitionRegistry;
    enum class LoadKind;

    /// Mutable fields of a model definition. Tensor entries retain their autograd edges.
    class DefinitionFields : public torch::CustomClassHolder, public Serializable
    {
      public:
        /// Returns initialized persistent definition attributes in their native value types.
        Fields _serialize() const override;
        using IndexMember = DefinitionMember<IndexTables> MeshSetsMembers::*;
        using FaceSelection = c10::List<std::tuple<at::Tensor, int64_t>>;
        using Edge = std::tuple<int64_t, int64_t>;
        using Connectivity = c10::Dict<std::string, c10::List<at::Tensor>>;

        /// Class of the domain object represented by these fields.
        std::string m_type;

        /// Creates the native fields for one concrete model class.
        /// @param[in] p_type Base-to-derived class name separated by dots.
        explicit DefinitionFields(std::string p_type);
        /// Publishes constructor fields together while preserving this object's registry identity.
        /// A failed conversion or validation leaves the previous definition intact.
        /// @param[in] p_initialize Callback that fills the staged definition.
        template <class Initialize> void initialize(Initialize p_initialize)
        {
            std::lock_guard lock(this->m_mutex);
            DefinitionFields staged(this->m_type);
            staged.m_classes = this->m_classes;
            staged.m_members = this->m_members;
            staged.m_midpoints = this->m_midpoints;
            staged.m_midpoints_initialized = this->m_midpoints_initialized;
            p_initialize(staged);
            this->m_members = std::move(staged.m_members);
            this->m_midpoints.swap(staged.m_midpoints);
            this->m_midpoints_initialized = staged.m_midpoints_initialized;
        }
        /// Copies field bindings while sharing the tensor values.
        /// @return Independent definition with shared tensor storage.
        c10::intrusive_ptr<DefinitionFields> copy() const;
        /// Returns an identity shared by all language wrappers for this object.
        /// @return Identifier valid for the lifetime of this definition.
        int64_t identity() const;
        /// Returns whether this object implements the requested built-in class interface.
        /// @param[in] p_class Built-in interface to check.
        /// @return Whether the definition implements the requested interface.
        bool supports(DefinitionClass p_class) const
        {
            return this->m_classes.test(static_cast<size_t>(p_class));
        }

        /// Returns the names of fields assigned to this object.
        /// @return Names of fields that are present, including explicitly cleared fields.
        std::vector<std::string> names() const;
        /// Returns the current value of a named field.
        /// @param[in] p_name Registered field name.
        /// @return Current value, including None for an explicitly cleared field.
        /// @throws std::out_of_range If the extension field is absent.
        c10::IValue get(const std::string &p_name) const;
        /// Replaces a field while retaining ownership of its tensor storage.
        /// @param[in] p_name Registered field name.
        /// @param[in] p_value Value to move into the field.
        void set(const std::string &p_name, c10::IValue p_value);
        /// Reads a declared member under the definition lock.
        /// @param[in] p_member Pointer-to-member selecting a statically declared field.
        /// @return Current value, with shared ownership of tensor or object storage.
        template <class Member> c10::IValue read(Member p_member) const
        {
            std::lock_guard lock(this->m_mutex);
            return this->m_members.read(p_member);
        }
        /// Updates a declared member under the definition lock.
        /// @param[in] p_member Pointer-to-member selecting a statically declared field.
        /// @param[in] p_value Value to move into the member.
        template <class Member> void write(Member p_member, c10::IValue p_value)
        {
            std::lock_guard lock(this->m_mutex);
            this->m_members.write(p_member, std::move(p_value));
        }
        /// Reads a declared property in its native type while holding the definition lock.
        /// @param[in] p_member Slot in the definition's typed property groups.
        /// @return A copy of the property or an empty optional if explicitly cleared.
        template <class T, class Group> std::optional<T> get_field(DefinitionMember<T> Group::*p_member) const
        {
            std::lock_guard lock(this->m_mutex);
            const auto &field = this->m_members.field(p_member);
            TORCH_CHECK_INDEX(field.m_initialized, "Uninitialized definition attribute");
            return field.m_value;
        }
        /// Returns the typed value of a common model-object field.
        /// @param[in] p_member Field declared by BaseObj.
        /// @return Independent value of the selected field.
        template <class T> std::optional<T> get_object_field(std::optional<T> BaseObj::*p_member) const
        {
            std::lock_guard lock(this->m_mutex);
            return this->m_members.object_field(p_member);
        }
        /// Replaces a typed model-object field.
        /// @param[in] p_member Field declared by BaseObj.
        /// @param[in] p_value Value to store.
        template <class T> void set_object_field(std::optional<T> BaseObj::*p_member, std::optional<T> p_value)
        {
            std::lock_guard lock(this->m_mutex);
            this->m_members.set_object_field(p_member, std::move(p_value));
        }

        /// Restores the common object fields to their constructor defaults.
        void reset_base_obj();
        /// Assigns the position of this object in the redundant-coordinate list.
        /// @param[in] p_index Position assigned by the assembly.
        void set_RGC_index(int64_t p_index);
        /// Runs the common model-object initialization against the current assembly layout.
        /// @param[in] p_assembly Assembly whose layout owns this object.
        void initialize_object(const Assembly &p_assembly);

        /// Initializes the concrete boundary and publishes its resolved RGC target to the bindings.
        /// @param[in] p_assembly Assembly with its coordinate layout allocated.
        void initialize_boundary(const Assembly &p_assembly);
        /// Returns the concrete boundary represented by the editable fields.
        /// @param[in] p_initialized Whether to copy the resolved target fields.
        /// @return Boundary with its prepared target fields when available.
        std::unique_ptr<BaseBoundary> boundary(bool p_initialized = true) const;
        /// Initializes the rigid coupling and publishes its resolved targets to the bindings.
        /// @param[in] p_assembly Assembly with its coordinate layout allocated.
        void initialize_couple(const Assembly &p_assembly);
        /// Returns the concrete coupling represented by the editable fields.
        /// @param[in] p_offsets Optional prefix sums of the redundant coordinate counts.
        /// @return Coupling with its prepared target fields when available.
        Couple couple(at::IntArrayRef p_offsets = {}) const;

        /// Identifies the numerical load represented by this definition.
        /// @return Concrete load kind, or no value for a generic or custom definition.
        std::optional<LoadKind> load_kind() const;
        /// Returns the editable load parameters.
        /// @return Scalar pressure or the prescribed parameter tensor for other load types.
        at::Tensor load_parameters() const;
        /// Replaces the editable load parameters while retaining their autograd history.
        /// @param[in] p_parameters Scalar, sequence or tensor in the load's parameter order.
        void set_load_parameters(const c10::IValue &p_parameters);

        /// Retrieves an owned namespace of child objects such as element blocks or materials.
        /// @param[in] p_name Name of the child registry member.
        /// @return Shared ownership of the registered child definitions.
        c10::intrusive_ptr<DefinitionRegistry> children(const std::string &p_name) const;
        /// Attaches a prepared namespace to its parent in a single update.
        /// @param[in] p_name Name of the child registry member.
        /// @param[in] p_children Registry whose ownership is transferred into the definition.
        void set_children(const std::string &p_name, c10::intrusive_ptr<DefinitionRegistry> p_children);
        /// Returns the material contributions of the element block.
        /// @return Material names and matching zero-based rows, with None for a whole-block assignment.
        std::tuple<std::vector<std::string>, std::vector<std::optional<at::Tensor>>> material_contributions()
            const;

        /// Assigns an integer sequence, including an empty list.
        /// @param[in] p_name Name of the integer-list field.
        /// @param[in] p_values Indices in caller order, moved into the definition.
        void set_indices(const std::string &p_name, std::vector<int64_t> p_values);
        /// Replaces a named collection of local mesh index tables.
        /// @param[in] p_name Name of the index-table collection.
        /// @param[in] p_tables Set names and their local zero-based index tensors.
        void set_tables(const std::string &p_name, c10::Dict<std::string, at::Tensor> p_tables);
        /// Lists the sets in one collection, preserving registration order.
        /// @param[in] p_name Name of the index-table collection.
        /// @return Registered set names.
        std::vector<std::string> table_names(const std::string &p_name) const;
        /// Returns a tensor sharing the editable storage of one set.
        /// @param[in] p_name Name of the index-table collection.
        /// @param[in] p_key Registered set name.
        /// @return Local index tensor sharing its registered storage.
        at::Tensor table(const std::string &p_name, const std::string &p_key) const;
        /// Updates one named index set.
        /// @param[in] p_name Name of the index-table collection.
        /// @param[in] p_key Set name to add or replace.
        /// @param[in] p_rows Local zero-based indices to store.
        void set_table(const std::string &p_name, const std::string &p_key, at::Tensor p_rows);
        /// Removes one named index set.
        /// @param[in] p_name Name of the index-table collection.
        /// @param[in] p_key Registered set name to erase.
        void erase_table(const std::string &p_name, const std::string &p_key);
        /// Lists the user-defined names in a declared mesh table.
        /// @param[in] p_member Declared mesh-set member.
        /// @return Names available in the selected member.
        std::vector<std::string> index_names(IndexMember p_member) const;
        /// Reads the shared index tensor for a user-defined set.
        /// @param[in] p_member Declared mesh-set member.
        /// @param[in] p_key Registered set name.
        /// @return Zero-based indices in the part's local order.
        at::Tensor index_set(IndexMember p_member, const std::string &p_key) const;
        /// Replaces a single selection in its owning table.
        /// @param[in] p_member Declared mesh-set member.
        /// @param[in] p_key Set name to add or replace.
        /// @param[in] p_rows Zero-based local indices to store.
        void set_index_set(IndexMember p_member, const std::string &p_key, at::Tensor p_rows);
        /// Removes a single selection from its owning table.
        /// @param[in] p_member Declared mesh-set member.
        /// @param[in] p_key Registered set name to erase.
        void erase_index_set(IndexMember p_member, const std::string &p_key);

        /// Lists named face selections.
        /// @return Names of the available surface selections.
        std::vector<std::string> face_names() const;
        /// Returns the selected element labels and side numbers for a named surface.
        /// @param[in] p_key Registered surface name.
        /// @return Pairs of original element labels and side numbers.
        FaceSelection faces(const std::string &p_key) const;
        /// Replaces named oriented surface selections atomically.
        /// @param[in] p_faces Surface names with element-label tensors and side numbers.
        void set_faces(c10::Dict<std::string, FaceSelection> p_faces);
        /// Updates one surface without replacing the surrounding mapping.
        /// @param[in] p_key Surface name to add or replace.
        /// @param[in] p_faces Element labels and side numbers for the selection.
        void set_face(const std::string &p_key, FaceSelection p_faces);
        /// Removes a named face selection and its cached connectivity.
        /// @param[in] p_key Registered surface name.
        void erase_face(const std::string &p_key);
        /// Restores integration faces for meshes archived without their element-side labels.
        /// @param[in] p_cells Surface names with zero-based local connectivity blocks.
        void set_connectivity(Connectivity p_cells);
        /// Appends a face block from a placed native archive.
        /// @param[in] p_key Surface name receiving the new block.
        /// @param[in] p_cells Zero-based local indices with one row per face.
        void append_connectivity(const std::string &p_key, const at::Tensor &p_cells);
        /// Returns native integration faces for an authored or restored surface.
        /// @param[in] p_key Registered surface name.
        /// @return Face blocks grouped by width with zero-based local node indices.
        std::vector<at::Tensor> named_surface(const std::string &p_key) const;
        /// Collects oriented faces across registered element blocks for the requested original labels.
        /// @param[in] p_labels Tensors of original element labels, one per side selection.
        /// @param[in] p_sides Side numbers in the same order as the element-label tensors.
        /// @return Oriented local connectivity grouped by face width.
        std::vector<at::Tensor> surface_cells(const std::vector<at::Tensor> &p_labels,
                                              const std::vector<int64_t> &p_sides) const;

        /// Returns directed edges in the midpoint mapping.
        /// @return Directed pairs of local start and end node indices.
        std::vector<Edge> midpoint_keys() const;
        /// Finds the midpoint assigned to a directed edge.
        /// @param[in] p_edge Local start and end node indices.
        /// @return Local midpoint index when the directed edge is registered.
        std::optional<int64_t> midpoint(Edge p_edge) const;
        /// Replaces the directed edge-to-midpoint mapping from rows [start, end, midpoint].
        /// @param[in] p_rows Three-column tensor of zero-based local node indices.
        void set_midpoints(const at::Tensor &p_rows);
        /// Inserts, replaces or removes the midpoint assigned to one directed edge.
        /// @param[in] p_edge Local start and end node indices.
        /// @param[in] p_node Local midpoint index or None to remove the assignment.
        void set_midpoint(Edge p_edge, const std::optional<int64_t> &p_node);
        /// Collects like-typed solid blocks in caller order, preserving their element labels.
        /// @param[in] p_names Registered solid block names in concatenation order.
        /// @return Cell type, zero-based connectivity and original element labels.
        std::tuple<std::string, at::Tensor, at::Tensor> merge_blocks(
            const std::vector<std::string> &p_names) const;
        /// Checks replacement names and elevates the selected linear mesh and node sets.
        /// @param[in] p_names Linear solid block names in elevation order.
        /// @param[in] p_new_names Replacement names in the same order as the source blocks.
        /// @param[in] p_sets Names of node sets to expand with edge midpoints.
        /// @return Elevated nodes, cell types, connectivity, edge midpoint rows and expanded node sets.
        std::tuple<at::Tensor, std::vector<std::string>, std::vector<at::Tensor>, at::Tensor,
                   std::vector<at::Tensor>>
        elevate_blocks(const std::vector<std::string> &p_names, const std::vector<std::string> &p_new_names,
                       const std::vector<std::string> &p_sets) const;

      private:
        mutable std::mutex m_mutex;
        std::map<std::string, c10::IValue> m_fields;
        std::map<Edge, int64_t> m_midpoints;
        bool m_midpoints_initialized = false;
        DefinitionMembers m_members;
        std::bitset<static_cast<size_t>(DefinitionClass::Count)> m_classes;
    };

    /// Named, insertion-ordered objects in one editable assembly namespace.
    class DefinitionRegistry : public torch::CustomClassHolder
    {
      public:
        /// Lists object names in registration order.
        /// @return Registered names in insertion order.
        std::vector<std::string> names() const;
        /// Returns the number of registrations.
        /// @return Number of objects registered under distinct names.
        int64_t size() const;
        /// Checks whether a name is registered.
        /// @param[in] p_name Name to look up.
        /// @return Whether the registry contains the name.
        bool contains(const std::string &p_name) const;
        /// Returns a registered definition.
        /// @param[in] p_name Registered name.
        /// @return Shared ownership of the stored definition.
        /// @throws std::out_of_range If the name is missing.
        c10::intrusive_ptr<DefinitionFields> get(const std::string &p_name) const;
        /// Iterates definitions in deterministic solver order.
        /// @return Definitions keyed by name in lexical solver order.
        std::map<std::string, c10::intrusive_ptr<DefinitionFields>> entries() const;

        /// Publishes the names in lexical order for assembly initialization.
        void sort();
        /// Registers a definition under an explicit or automatically generated name.
        /// @param[in] p_name Explicit name, or None for automatic generation.
        /// @param[in] p_prefix Prefix for generated names.
        /// @param[in] p_fields Shared definition to retain in the registry.
        /// @return Name committed to the registry.
        std::string add(const std::optional<std::string> &p_name, const std::string &p_prefix,
                        c10::intrusive_ptr<DefinitionFields> p_fields);
        /// Atomically replaces a namespace, keeping existing registry views live.
        /// @param[in] p_names Replacement names in insertion order.
        /// @param[in] p_fields Definitions in the same order as the replacement names.
        /// @throws c10::ValueError If the inputs differ in length or a name is empty or duplicated.
        void replace(std::vector<std::string> p_names,
                     const std::vector<c10::intrusive_ptr<DefinitionFields>> &p_fields);
        /// Removes a named registration and returns whether its last alias was removed.
        /// @param[in] p_name Registered name to erase.
        /// @return Whether no remaining registration refers to the removed definition.
        bool erase(const std::string &p_name);

      private:
        mutable std::mutex m_mutex;
        std::vector<std::string> m_order;
        std::map<std::string, c10::intrusive_ptr<DefinitionFields>> m_objects;
    };

} // namespace torchfea
