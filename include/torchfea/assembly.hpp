#pragma once

#include "components.hpp"
#include "loads.hpp"

namespace torchfea::api
{
    /// Assembled residual and sparse tangent entries.
    class System : public detail::Handle<torchfea_handle_system, torchfea_destroy_System>
    {
    public:
        using Handle::Handle;

        /// Retains the residual [dof].
        /// @return Force tensor.
        [[nodiscard]] Tensor get_force() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_System_get_force, this->get()));
        }

        /// Retains the zero-based int64 COO coordinates [2,nnz].
        /// @return Indices tensor.
        [[nodiscard]] Tensor get_indices() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_System_get_indices, this->get()));
        }

        /// Retains the tangent coefficients [nnz].
        /// @return Values tensor.
        [[nodiscard]] Tensor get_values() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_System_get_values, this->get()));
        }
    };

    /// Read-only assembly borrowed from a controller or objective callback.
    class Assembly : public detail::View<const torchfea_handle_assembly>
    {
    public:
        using View::View;

        /// Borrows a read-only part from an Assembly view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] Part get_part(const std::string &p_name) const
        {
            return Part(detail::output<const torchfea_handle_part *>(torchfea_function_Assembly_get_part, this->get(),
                                                                     p_name.c_str()));
        }

        /// Counts independent coordinates.
        /// @return Num gc dofs.
        [[nodiscard]] std::uint64_t get_num_gc_dofs() const
        {
            return detail::output<std::uint64_t>(torchfea_function_Assembly_get_num_gc_dofs, this->get());
        }

        /// Counts full coordinates.
        /// @return Num rgc dofs.
        [[nodiscard]] std::uint64_t get_num_rgc_dofs() const
        {
            return detail::output<std::uint64_t>(torchfea_function_Assembly_get_num_rgc_dofs, this->get());
        }

        /// Locates the load block in full coordinates.
        /// @param[in] p_name Required nonempty registered name.
        /// @return start, end, in that order.
        [[nodiscard]] std::pair<std::int64_t, std::int64_t> get_load_rgc_slice(const std::string &p_name) const
        {
            std::int64_t start{};
            std::int64_t end{};
            detail::check(torchfea_function_Assembly_get_load_rgc_slice(this->get(), p_name.c_str(), &start, &end));
            return {start, end};
        }

        /// Locates the constraint block in full coordinates.
        /// @param[in] p_name Required nonempty registered name.
        /// @return start, end, in that order.
        [[nodiscard]] std::pair<std::int64_t, std::int64_t> get_constraint_rgc_slice(const std::string &p_name) const
        {
            std::int64_t start{};
            std::int64_t end{};
            detail::check(
                torchfea_function_Assembly_get_constraint_rgc_slice(this->get(), p_name.c_str(), &start, &end));
            return {start, end};
        }

        /// Locates the boundary block in full coordinates.
        /// @param[in] p_name Required nonempty registered name.
        /// @return start, end, in that order.
        [[nodiscard]] std::pair<std::int64_t, std::int64_t> get_boundary_rgc_slice(const std::string &p_name) const
        {
            std::int64_t start{};
            std::int64_t end{};
            detail::check(torchfea_function_Assembly_get_boundary_rgc_slice(this->get(), p_name.c_str(), &start, &end));
            return {start, end};
        }

        /// Locates an instance or reference point in full coordinates.
        /// @param[in] p_name Required nonempty registered name.
        /// @return start, end, in that order.
        [[nodiscard]] std::pair<std::int64_t, std::int64_t> get_rgc_slice(const std::string &p_name) const
        {
            std::int64_t start{};
            std::int64_t end{};
            detail::check(torchfea_function_Assembly_get_rgc_slice(this->get(), p_name.c_str(), &start, &end));
            return {start, end};
        }

        /// Returns the driving RGC indices for a named constraint.
        /// @param[in] p_name Registered constraint name.
        /// @return Constraint input dofs tensor.
        [[nodiscard]] Tensor get_constraint_input_dofs(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_get_constraint_input_dofs,
                                                                   this->get(), p_name.c_str()));
        }

        /// Returns the dependent RGC indices for a named constraint.
        /// @param[in] p_name Registered constraint name.
        /// @return Constraint output dofs tensor.
        [[nodiscard]] Tensor get_constraint_output_dofs(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_Assembly_get_constraint_output_dofs, this->get(), p_name.c_str()));
        }

        /// Returns the prescribed RGC indices for a named boundary.
        /// @param[in] p_name Registered boundary name.
        /// @return Boundary output dofs tensor.
        [[nodiscard]] Tensor get_boundary_output_dofs(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_get_boundary_output_dofs,
                                                                   this->get(), p_name.c_str()));
        }

        /// Independent GC-to-RGC index vector.
        /// @return Free rgc indices tensor.
        [[nodiscard]] Tensor get_free_rgc_indices() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_get_free_rgc_indices, this->get()));
        }

        /// Creates a zero vector of independent coordinates.
        /// @return Initial gc tensor.
        [[nodiscard]] Tensor get_initial_gc() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_get_initial_gc, this->get()));
        }

        /// Reconstructs CPU displacements from the model and its current geometry.
        /// @param[in] p_gc Required reduced displacement vector.
        /// @return Gc to rgc tensor.
        [[nodiscard]] Tensor gc_to_rgc(const Tensor &p_gc) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_gc_to_rgc, this->get(),
                                                                   p_gc.get()));
        }

        /// Borrows a read-only load from an Assembly view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] BaseLoad get_load(const std::string &p_name) const
        {
            return BaseLoad(detail::output<const torchfea_handle_load *>(torchfea_function_Assembly_get_load,
                                                                         this->get(), p_name.c_str()));
        }

        /// Borrows a read-only instance from an Assembly view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] Instance get_instance(const std::string &p_name) const
        {
            return Instance(detail::output<const torchfea_handle_instance *>(torchfea_function_Assembly_get_instance,
                                                                             this->get(), p_name.c_str()));
        }

        /// Borrows a read-only reference point from an Assembly view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] ReferencePoint get_reference_point(const std::string &p_name) const
        {
            return ReferencePoint(detail::output<const torchfea_handle_reference_point *>(
                torchfea_function_Assembly_get_reference_point, this->get(), p_name.c_str()));
        }

        /// Reports whether the assembly completed geometry and workspace preparation.
        /// @return True when the queried condition holds.
        [[nodiscard]] bool is_prepared() const
        {
            return detail::output<std::int32_t>(torchfea_function_Assembly_is_prepared, this->get()) != 0;
        }

        /// Assembles force before elimination at the current load state.
        /// @param[in] p_gc Required reduced displacement vector.
        /// @return Assemble rgc force tensor.
        [[nodiscard]] Tensor assemble_rgc_force(const Tensor &p_gc) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_assemble_rgc_force,
                                                                   this->get(), p_gc.get()));
        }

        /// Assembles the reduced residual at the current load state.
        /// @param[in] p_gc Required reduced displacement vector.
        /// @return Assemble gc force tensor.
        [[nodiscard]] Tensor assemble_gc_force(const Tensor &p_gc) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_assemble_gc_force,
                                                                   this->get(), p_gc.get()));
        }

        /// Evaluates the total potential energy at the current load state.
        /// @param[in] p_gc Required reduced displacement vector.
        /// @return Total potential energy tensor.
        [[nodiscard]] Tensor total_potential_energy(const Tensor &p_gc) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_total_potential_energy,
                                                                   this->get(), p_gc.get()));
        }

        /// Copies the latest full coordinate workspace.
        /// @return Rgc tensor.
        [[nodiscard]] Tensor get_rgc() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Assembly_get_rgc, this->get()));
        }

        /// Assembles the reduced residual and COO tangent at the current load state.
        /// @param[in] p_gc Reduced coordinates [num_gc_dofs].
        /// @return An owned System handle.
        [[nodiscard]] System assemble_gc_system(const Tensor &p_gc) const
        {
            return System(detail::output<torchfea_handle_system *>(torchfea_function_Assembly_assemble_gc_system,
                                                                   this->get(), p_gc.get()));
        }

        /// Assembles the full residual and COO tangent at the current load state.
        /// @param[in] p_gc Reduced coordinates [num_gc_dofs].
        /// @return An owned System handle.
        [[nodiscard]] System assemble_rgc_system(const Tensor &p_gc) const
        {
            return System(detail::output<torchfea_handle_system *>(torchfea_function_Assembly_assemble_rgc_system,
                                                                   this->get(), p_gc.get()));
        }

        /// Reads the actual worker device.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_device() const
        {
            return detail::text(detail::output<const char *>(torchfea_function_Assembly_get_device, this->get()));
        }
    };

    /// A controller-owned assembly that can be prepared and loaded.
    class MutableAssembly : public Assembly
    {
    public:
        /// Borrow a mutable assembly until its controller reinitializes it.
        /// @param[in] p_assembly Live assembly supplied by the controller.
        explicit MutableAssembly(torchfea_handle_assembly *p_assembly) noexcept : Assembly(p_assembly) {}

        using Assembly::get;

        /// Borrow the writable assembly.
        /// @return Controller-owned C handle.
        [[nodiscard]] torchfea_handle_assembly *get() noexcept
        {
            return const_cast<torchfea_handle_assembly *>(Assembly::get());
        }

        /// Prepares CPU calculation data for the initialized model. Component views remain valid.
        void prepare() { detail::check(torchfea_function_Assembly_prepare(this->get())); }

        /// Sets the component loads before evaluating forces and energy at a given GC.
        /// @param[in] p_start Parent targets, nullptr for a root step.
        /// @param[in] p_target Required target values for every load.
        /// @param[in] p_alpha Fraction from start to target in [0, 1].
        void apply(const WorkCondition *p_start, const WorkCondition &p_target, double p_alpha)
        {
            detail::check(torchfea_function_Assembly_apply(this->get(), p_start ? p_start->get() : nullptr,
                                                           p_target.get(), p_alpha));
        }
    };
}
