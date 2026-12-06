#pragma once

#include "model/definition_members.h"
#include <bitset>
#include <map>
#include <mutex>

namespace torchfea
{
    class DefinitionRegistry;
    class DefinitionFields;

    /// Mutable fields of a model definition. Tensor entries retain their autograd edges.
    class DefinitionFields : public torch::CustomClassHolder
    {
      public:
        /// Creates the native fields for one concrete model class.
        explicit DefinitionFields(std::string p_type);
        /// Publishes constructor fields together while preserving this object's registry identity.
        /// A failed conversion or validation leaves the previous definition intact.
        template <class Initialize> void initialize(Initialize p_initialize)
        {
            std::lock_guard lock(m_mutex);
            DefinitionFields staged(m_type);
            staged.m_classes = m_classes;
            staged.m_members = m_members;
            staged.m_midpoints = m_midpoints;
            staged.m_midpoints_initialized = m_midpoints_initialized;
            p_initialize(staged);
            m_members = std::move(staged.m_members);
            m_midpoints.swap(staged.m_midpoints);
            m_midpoints_initialized = staged.m_midpoints_initialized;
        }
        /// Returns whether this object implements the requested built-in class interface.
        bool supports(DefinitionClass p_class) const
        {
            return m_classes.test(static_cast<size_t>(p_class));
        }
        /// Class of the domain object represented by these fields.
        std::string m_type;
        /// Assigns an integer sequence, including an empty list.
        void set_indices(const std::string &p_name, std::vector<int64_t> p_values);
        /// Replaces a named collection of local mesh index tables.
        void set_tables(const std::string &p_name, c10::Dict<std::string, at::Tensor> p_tables);
        /// Lists the sets in one collection, preserving registration order.
        std::vector<std::string> table_names(const std::string &p_name) const;
        /// Returns a tensor sharing the editable storage of one set.
        at::Tensor table(const std::string &p_name, const std::string &p_key) const;
        using IndexMember = DefinitionMember<IndexTables> MeshSetsMembers::*;
        /// Lists the user-defined names in a declared mesh table.
        std::vector<std::string> index_names(IndexMember p_member) const;
        /// Reads the shared index tensor for a user-defined set.
        at::Tensor index_set(IndexMember p_member, const std::string &p_key) const;
        /// Replaces a single selection in its owning table.
        void set_index_set(IndexMember p_member, const std::string &p_key, at::Tensor p_rows);
        /// Removes a single selection from its owning table.
        void erase_index_set(IndexMember p_member, const std::string &p_key);
        /// Lists named face selections.
        std::vector<std::string> face_names() const;
        /// Removes a named face selection and its cached connectivity.
        void erase_face(const std::string &p_key);
        /// Updates one named index set.
        void set_table(const std::string &p_name, const std::string &p_key, at::Tensor p_rows);
        /// Removes one named index set.
        void erase_table(const std::string &p_name, const std::string &p_key);
        /// Retrieves an owned namespace of child objects such as element blocks or materials.
        c10::intrusive_ptr<DefinitionRegistry> children(const std::string &p_name) const;
        /// Attaches a prepared namespace to its parent in a single update.
        void set_children(const std::string &p_name, c10::intrusive_ptr<DefinitionRegistry> p_children);
        /// Returns active material names and their optional local element rows.
        std::tuple<std::vector<std::string>, std::vector<std::optional<at::Tensor>>> material_contributions()
            const;
        using FaceSelection = c10::List<std::tuple<at::Tensor, int64_t>>;
        using Edge = std::tuple<int64_t, int64_t>;
        /// Replaces named oriented surface selections atomically.
        void set_faces(c10::Dict<std::string, FaceSelection> p_faces);
        /// Returns the selected element labels and side numbers for a named surface.
        FaceSelection faces(const std::string &p_key) const;
        /// Updates one surface without replacing the surrounding mapping.
        void set_face(const std::string &p_key, FaceSelection p_faces);
        using Connectivity = c10::Dict<std::string, c10::List<at::Tensor>>;
        /// Restores integration faces for meshes archived without their element-side labels.
        void set_connectivity(Connectivity p_cells);
        /// Appends a face block from a placed native archive.
        void append_connectivity(const std::string &p_key, const at::Tensor &p_cells);
        /// Returns native integration faces for an authored or restored surface.
        std::vector<at::Tensor> named_surface(const std::string &p_key) const;
        /// Replaces the directed edge-to-midpoint mapping from rows [start, end, midpoint].
        void set_midpoints(const at::Tensor &p_rows);
        /// Returns directed edges in the midpoint mapping.
        std::vector<Edge> midpoint_keys() const;
        /// Finds the midpoint assigned to a directed edge.
        std::optional<int64_t> midpoint(Edge p_edge) const;
        /// Inserts, replaces or removes the midpoint assigned to one directed edge.
        void set_midpoint(Edge p_edge, const std::optional<int64_t> &p_node);
        /// Collects like-typed solid blocks in caller order, preserving their element labels.
        std::tuple<std::string, at::Tensor, at::Tensor> merge_blocks(
            const std::vector<std::string> &p_names) const;
        /// Checks replacement names and elevates the selected linear mesh and node sets.
        std::tuple<at::Tensor, std::vector<std::string>, std::vector<at::Tensor>, at::Tensor,
                   std::vector<at::Tensor>>
        elevate_blocks(const std::vector<std::string> &p_names, const std::vector<std::string> &p_new_names,
                       const std::vector<std::string> &p_sets) const;
        /// Collects oriented faces across registered element blocks for the requested original labels.
        std::vector<at::Tensor> surface_cells(const std::vector<at::Tensor> &p_labels,
                                              const std::vector<int64_t> &p_sides) const;
        /// Returns the names of fields assigned to this object.
        std::vector<std::string> names() const;
        /// Reads a declared member under the definition lock.
        template <class T, class Group> c10::IValue read(DefinitionMember<T> Group::*p_member) const
        {
            std::lock_guard lock(m_mutex);
            return m_members.field(p_member).get();
        }
        /// Updates a declared member under the definition lock.
        template <class T, class Group> void write(DefinitionMember<T> Group::*p_member, c10::IValue p_value)
        {
            std::lock_guard lock(m_mutex);
            m_members.edit(p_member).set(std::move(p_value));
        }
        /// Returns the current value of a named field.
        c10::IValue get(const std::string &p_name) const;
        /// Replaces a field while retaining ownership of its tensor storage.
        void set(const std::string &p_name, c10::IValue p_value);
        /// Copies field bindings while sharing the tensor values.
        c10::intrusive_ptr<DefinitionFields> copy() const;
        /// Returns an identity shared by all language wrappers for this object.
        int64_t identity() const;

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
        std::vector<std::string> names() const;
        /// Returns the number of registrations.
        int64_t size() const;
        /// Returns the name at its insertion index.
        std::string name_at(int64_t p_index) const;
        /// Returns the insertion index for a registered object name.
        int64_t index_of(const std::string &p_name) const;
        /// Checks whether a name is registered.
        bool contains(const std::string &p_name) const;
        /// Returns a registered definition.
        c10::intrusive_ptr<DefinitionFields> get(const std::string &p_name) const;
        /// Registers a definition under an explicit or automatically generated name.
        std::string add(const std::optional<std::string> &p_name, const std::string &p_prefix,
                        c10::intrusive_ptr<DefinitionFields> p_fields);
        /// Atomically replaces a namespace, keeping existing registry views live.
        void replace(std::vector<std::string> p_names,
                     const std::vector<c10::intrusive_ptr<DefinitionFields>> &p_fields);
        /// Iterates definitions in deterministic solver order.
        std::map<std::string, c10::intrusive_ptr<DefinitionFields>> entries() const;
        /// Removes a named registration and returns whether its last alias was removed.
        bool erase(const std::string &p_name);

      private:
        mutable std::mutex m_mutex;
        std::vector<std::string> m_order;
        std::map<std::string, c10::intrusive_ptr<DefinitionFields>> m_objects;
    };

    /// Owns the editable object graph, its coordinate layout and the compiled item definitions.
    class AssemblyDefinition : public torch::CustomClassHolder
    {
      public:
        /// Creates the six namespaces of an editable assembly.
        AssemblyDefinition() = default;
        /// Returns the editable parts registry.
        c10::intrusive_ptr<DefinitionRegistry> parts() const
        {
            return m_parts;
        }
        /// Returns the editable instances registry.
        c10::intrusive_ptr<DefinitionRegistry> instances() const
        {
            return m_instances;
        }
        /// Returns the editable loads registry.
        c10::intrusive_ptr<DefinitionRegistry> loads() const
        {
            return m_loads;
        }
        /// Returns the editable boundaries registry.
        c10::intrusive_ptr<DefinitionRegistry> boundaries() const
        {
            return m_boundaries;
        }
        /// Returns the editable constraints registry.
        c10::intrusive_ptr<DefinitionRegistry> constraints() const
        {
            return m_constraints;
        }
        /// Returns the editable reference points registry.
        c10::intrusive_ptr<DefinitionRegistry> reference_points() const
        {
            return m_reference_points;
        }

        /// Returns a live view of a named namespace.
        c10::intrusive_ptr<DefinitionRegistry> registry(const std::string &p_kind) const;
        /// Resolves an object name within one namespace or across the model.
        std::string resolve(const std::string &p_kind, const std::string &p_name) const;
        /// Freezes all placed material parameters in a single numerical snapshot.
        int64_t material_snapshot(int64_t p_id) const;
        /// Compiles registered loads, references and constraints on a placed mesh snapshot.
        int64_t compile() const;
        /// Allocates redundant fields and assigns offsets to the registered objects.
        void initialize_layout();
        /// Returns the prefix sums of redundant coordinate counts.
        std::vector<int64_t> offsets() const
        {
            return m_offsets;
        }
        /// Returns the current redundant coordinate tensors.
        std::vector<at::Tensor> coordinates() const
        {
            return m_coordinates;
        }
        /// Updates the redundant coordinates after a solve.
        void set_coordinates(std::vector<at::Tensor> p_fields)
        {
            m_coordinates = std::move(p_fields);
        }
        /// Collects placed reference coordinates, retaining geometry and placement gradients.
        at::Tensor nodes() const;
        /// Expands a reduced state into the editable objects' individual coordinate blocks.
        std::vector<at::Tensor> expand(int64_t p_snapshot, const at::Tensor &p_gc) const;
        /// Projects per-object fields into the solver's independent coordinate order.
        at::Tensor reduce(int64_t p_snapshot, const std::vector<at::Tensor> &p_fields) const;
        /// Saves the dependency order of the user-supplied constraint strategies.
        void plan_constraints(const std::vector<std::string> &p_names, const std::vector<at::Tensor> &p_reads,
                              const std::vector<at::Tensor> &p_writes);
        /// Returns the producer-first constraint names.
        std::vector<std::string> constraint_names() const
        {
            return m_constraint_names;
        }

        using Flags = c10::Dict<std::string, std::optional<bool>>;
        using LoadValues = c10::Dict<std::string, at::Tensor>;
        using WorkCondition = std::tuple<Flags, Flags, Flags, Flags, LoadValues>;
        /// Captures activation flags and independent copies of current load values.
        WorkCondition work_conditions() const;
        /// Restores work conditions and reports whether the active coordinate map changed.
        bool set_work_conditions(const WorkCondition &p_conditions);
        /// Packs active load tensors in numerical assembly order, preserving their graph.
        at::Tensor parameters() const;

      private:
        c10::intrusive_ptr<DefinitionRegistry> m_parts = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_instances = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_loads = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_boundaries = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_constraints = c10::make_intrusive<DefinitionRegistry>();
        c10::intrusive_ptr<DefinitionRegistry> m_reference_points = c10::make_intrusive<DefinitionRegistry>();
        std::vector<std::string> m_constraint_names;
        std::vector<int64_t> m_offsets;
        std::vector<at::Tensor> m_coordinates;
    };
} // namespace torchfea
