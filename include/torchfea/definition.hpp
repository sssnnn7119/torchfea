#pragma once

#include "part.hpp"
#include "placement.hpp"
#include "loads.hpp"

namespace torchfea::api
{
    class AssemblyDefinition;

    /// Read the model owned by a controller or an editable definition.
    class AssemblyDefinitionView : public detail::View<const torchfea_handle_assembly_definition>
    {
    public:
        using View::View;

        /// Computes the identity of a model from its persistent inputs.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_model_hash() const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_AssemblyDefinition_get_model_hash, this->get()));
        }

        /// Counts the registered load targets.
        /// @return Load count.
        [[nodiscard]] std::size_t get_load_count() const
        {
            return detail::output<std::size_t>(torchfea_function_AssemblyDefinition_get_load_count, this->get());
        }

        /// Reads a registered load name in map order.
        /// @param[in] p_index Zero-based load index.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_load_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_AssemblyDefinition_get_load_name, this->get(), p_index));
        }

        /// Copies the assembly definition for editing.
        /// @return An owned AssemblyDefinition handle.
        [[nodiscard]] AssemblyDefinition clone() const;

        /// Counts registered part entries.
        /// @return Part count.
        [[nodiscard]] std::size_t get_part_count() const
        {
            return detail::output<std::size_t>(torchfea_function_AssemblyDefinition_get_part_count, this->get());
        }

        /// Reads a registered part name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_part_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_AssemblyDefinition_get_part_name, this->get(), p_index));
        }

        /// Retains the named part definition independently of the assembly.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned PartDefinition handle.
        [[nodiscard]] PartDefinition get_part(const std::string &p_name) const
        {
            return PartDefinition(detail::output<torchfea_handle_part_definition *>(
                torchfea_function_AssemblyDefinition_get_part, this->get(), p_name.c_str()));
        }

        /// Counts registered instance entries.
        /// @return Instance count.
        [[nodiscard]] std::size_t get_instance_count() const
        {
            return detail::output<std::size_t>(torchfea_function_AssemblyDefinition_get_instance_count, this->get());
        }

        /// Reads a registered instance name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_instance_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_AssemblyDefinition_get_instance_name,
                                                             this->get(), p_index));
        }

        /// Retains the named instance definition independently of the assembly.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned InstanceDefinition handle.
        [[nodiscard]] InstanceDefinition get_instance(const std::string &p_name) const
        {
            return InstanceDefinition(detail::output<torchfea_handle_instance_definition *>(
                torchfea_function_AssemblyDefinition_get_instance, this->get(), p_name.c_str()));
        }

        /// Counts registered reference point entries.
        /// @return Reference point count.
        [[nodiscard]] std::size_t get_reference_point_count() const
        {
            return detail::output<std::size_t>(torchfea_function_AssemblyDefinition_get_reference_point_count,
                                               this->get());
        }

        /// Reads a registered reference point name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_reference_point_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(
                torchfea_function_AssemblyDefinition_get_reference_point_name, this->get(), p_index));
        }

        /// Retains the named reference point definition independently of the assembly.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned ReferencePointDefinition handle.
        [[nodiscard]] ReferencePointDefinition get_reference_point(const std::string &p_name) const
        {
            return ReferencePointDefinition(detail::output<torchfea_handle_reference_point_definition *>(
                torchfea_function_AssemblyDefinition_get_reference_point, this->get(), p_name.c_str()));
        }

        /// Counts registered constraint entries.
        /// @return Constraint count.
        [[nodiscard]] std::size_t get_constraint_count() const
        {
            return detail::output<std::size_t>(torchfea_function_AssemblyDefinition_get_constraint_count, this->get());
        }

        /// Reads a registered constraint name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_constraint_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_AssemblyDefinition_get_constraint_name,
                                                             this->get(), p_index));
        }

        /// Retains the named constraint definition independently of the assembly.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned ConstraintDefinition handle.
        [[nodiscard]] ConstraintDefinition get_constraint(const std::string &p_name) const
        {
            return ConstraintDefinition(detail::output<torchfea_handle_constraint_definition *>(
                torchfea_function_AssemblyDefinition_get_constraint, this->get(), p_name.c_str()));
        }

        /// Counts registered boundary entries.
        /// @return Boundary count.
        [[nodiscard]] std::size_t get_boundary_count() const
        {
            return detail::output<std::size_t>(torchfea_function_AssemblyDefinition_get_boundary_count, this->get());
        }

        /// Reads a registered boundary name.
        /// @param[in] p_index Zero-based index in map order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_boundary_name(std::size_t p_index) const
        {
            return detail::text(detail::output<const char *>(torchfea_function_AssemblyDefinition_get_boundary_name,
                                                             this->get(), p_index));
        }

        /// Retains the named boundary definition independently of the assembly.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned BoundaryDefinition handle.
        [[nodiscard]] BoundaryDefinition get_boundary(const std::string &p_name) const
        {
            return BoundaryDefinition(detail::output<torchfea_handle_boundary_definition *>(
                torchfea_function_AssemblyDefinition_get_boundary, this->get(), p_name.c_str()));
        }

        /// Retains the named load definition independently of the assembly.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return An owned LoadDefinition handle.
        [[nodiscard]] LoadDefinition get_load(const std::string &p_name) const
        {
            return LoadDefinition(detail::output<torchfea_handle_load_definition *>(
                torchfea_function_AssemblyDefinition_get_load, this->get(), p_name.c_str()));
        }
    };

    /// An editable model. A sensitivity callback borrows its temporary definition.
    class AssemblyDefinition : public AssemblyDefinitionView
    {
        using Owner = detail::Handle<torchfea_handle_assembly_definition, torchfea_destroy_AssemblyDefinition>;

    public:
        /// Create an empty model.
        AssemblyDefinition()
            : AssemblyDefinition(
                  detail::output<torchfea_handle_assembly_definition *>(torchfea_create_AssemblyDefinition))
        {
        }

        /// Take ownership of a definition returned by the C API.
        /// @param[in] p_owned Newly allocated definition.
        explicit AssemblyDefinition(torchfea_handle_assembly_definition *p_owned) noexcept
            : AssemblyDefinitionView(p_owned), m_owner(p_owned)
        {
        }

        /// Borrow an editable definition for the duration of an apply-design callback.
        /// @param[in] p_view Temporary assembly provided by the solver.
        /// @return Non-owning definition. It must not outlive the callback.
        [[nodiscard]] static AssemblyDefinition borrow(torchfea_handle_assembly_definition *p_view) noexcept
        {
            return AssemblyDefinition(p_view, nullptr);
        }

        using AssemblyDefinitionView::get;

        /// Borrow the editable model for a C call.
        /// @return Mutable reference to the definition supplied to this object.
        [[nodiscard]] torchfea_handle_assembly_definition *get() noexcept
        {
            return const_cast<torchfea_handle_assembly_definition *>(AssemblyDefinitionView::get());
        }

        /// Replaces the definition tree with another tree of immutable children.
        /// @param[in] p_source Source inputs, including any differentiable tensor fields.
        void assign(const AssemblyDefinitionView &p_source)
        {
            detail::check(torchfea_function_AssemblyDefinition_assign(this->get(), p_source.get()));
        }

        /// Replaces reference coordinates in a named part definition.
        /// @param[in] p_name Part name.
        /// @param[in] p_nodes Floating reference coordinates [node,3].
        void set_part_parameters(const std::string &p_name, const Tensor &p_nodes)
        {
            detail::check(
                torchfea_function_AssemblyDefinition_set_part_parameters(this->get(), p_name.c_str(), p_nodes.get()));
        }

        /// Adds or replaces a named part. The child handle can then be released.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_child Required live part definition handle.
        void set_part(const std::string &p_name, const PartDefinition &p_child)
        {
            detail::check(torchfea_function_AssemblyDefinition_set_part(this->get(), p_name.c_str(), p_child.get()));
        }

        /// Adds or replaces a named instance. The child handle can then be released.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_child Required live instance definition handle.
        void set_instance(const std::string &p_name, const InstanceDefinition &p_child)
        {
            detail::check(
                torchfea_function_AssemblyDefinition_set_instance(this->get(), p_name.c_str(), p_child.get()));
        }

        /// Adds or replaces a named reference point. The child handle can then be released.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_child Required live reference point definition handle.
        void set_reference_point(const std::string &p_name, const ReferencePointDefinition &p_child)
        {
            detail::check(
                torchfea_function_AssemblyDefinition_set_reference_point(this->get(), p_name.c_str(), p_child.get()));
        }

        /// Adds or replaces a named constraint. The child handle can then be released.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_child Required live constraint definition handle.
        void set_constraint(const std::string &p_name, const ConstraintDefinition &p_child)
        {
            detail::check(
                torchfea_function_AssemblyDefinition_set_constraint(this->get(), p_name.c_str(), p_child.get()));
        }

        /// Adds or replaces a named boundary. The child handle can then be released.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_child Required live boundary definition handle.
        void set_boundary(const std::string &p_name, const BoundaryDefinition &p_child)
        {
            detail::check(
                torchfea_function_AssemblyDefinition_set_boundary(this->get(), p_name.c_str(), p_child.get()));
        }

        /// Adds or replaces a named load. The child handle can then be released.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @param[in] p_child Required live load definition handle.
        void set_load(const std::string &p_name, const LoadDefinition &p_child)
        {
            detail::check(torchfea_function_AssemblyDefinition_set_load(this->get(), p_name.c_str(), p_child.get()));
        }

    private:
        AssemblyDefinition(torchfea_handle_assembly_definition *p_view, std::nullptr_t) noexcept
            : AssemblyDefinitionView(p_view), m_owner(nullptr)
        {
        }
        Owner m_owner;
    };

    inline AssemblyDefinition AssemblyDefinitionView::clone() const
    {
        return AssemblyDefinition(detail::output<torchfea_handle_assembly_definition *>(
            torchfea_function_AssemblyDefinition_clone, this->get()));
    }
}
