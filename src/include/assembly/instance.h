#pragma once

#include "part/part.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace torchfea
{
    struct CoordinateLayout;

    class Instance;

    /// Continuous rigid placement inputs.
    struct InstanceParameters final : ComponentParameters
    {
        using Model = Instance; ///< Model accepting these inputs.

        torch::Tensor m_translation; ///< Translation [3], undefined for zero.
        torch::Tensor m_rotation;    ///< Rotation vector [3], undefined for identity.

        /// Copies optional translation and rotation inputs into isolated storage.
        ///
        /// @param[in] p_translation Floating translation [3], undefined for zero.
        /// @param[in] p_rotation Floating rotation vector [3] in radians, undefined for identity.
        explicit InstanceParameters(const torch::Tensor &p_translation = {}, const torch::Tensor &p_rotation = {})
            : m_translation(_clone_tensor(p_translation)), m_rotation(_clone_tensor(p_rotation))
        {
        }

        /// Copies the part placement into independent storage while preserving the gradient history.
        ///
        /// @param[in] p_source Parameter fields to copy into independent storage.
        InstanceParameters(const InstanceParameters &p_source)
            : InstanceParameters(p_source.m_translation, p_source.m_rotation)
        {
        }

        /// Takes ownership of the source tensor handles without copying their data.
        InstanceParameters(InstanceParameters &&) noexcept = default;

        /// Transfers the source tensor handles into this parameter record.
        ///
        /// @return This updated parameter record.
        InstanceParameters &operator=(InstanceParameters &&) noexcept = default;

        /// Replaces the parameter fields with independent copies that preserve their gradient history.
        ///
        /// @param[in] p_source Parameter values to copy with their gradient history.
        /// @return This updated parameter record.
        InstanceParameters &operator=(const InstanceParameters &p_source) { return *this = p_source.clone(); }

        /// Copies the part placement fields for initialization without linking the model to the source graph.
        ///
        /// @return Independent initial values with no autograd history.
        InstanceParameters detached() const
        {
            return InstanceParameters(_detach_tensor(this->m_translation), _detach_tensor(this->m_rotation));
        }

        /// Copies each parameter field into independent tensor storage.
        ///
        /// @return Independent placement inputs retaining their autograd graphs.
        InstanceParameters clone() const { return InstanceParameters(this->m_translation, this->m_rotation); }
    };

    /// Construction inputs for one Instance model.
    struct InstanceDefinition final : ComponentDefinition, std::enable_shared_from_this<InstanceDefinition>
    {
        using Model = Instance; ///< Model created by this definition.

        using Parent = Assembly; ///< Direct model owner.

        std::string m_part_name;         ///< Registered part name.
        InstanceParameters m_parameters; ///< Initial inputs copied during model construction.

        /// Names the part to place and records its initial translation and rotation.
        ///
        /// @param[in] p_part Name of a part in the enclosing assembly.
        /// @param[in] p_parameters Initial rigid placement.
        explicit InstanceDefinition(std::string p_part, InstanceParameters p_parameters = InstanceParameters{})
            : m_part_name(std::move(p_part)), m_parameters(std::move(p_parameters))
        {
        }

        /// Creates a placement. The assembly binds its named part when creating the model.
        ///
        /// @return Model retaining an independent definition snapshot.
        std::shared_ptr<Instance> create_component() const { return this->clone()->_create_component(); }

        /// @return Independent InstanceDefinition snapshot.
        std::shared_ptr<const InstanceDefinition> clone() const
        {
            return std::make_shared<InstanceDefinition>(this->m_part_name, _copy_parameters(this->m_parameters));
        }

        /// Writes the persistent fields of InstanceDefinition in archive order.
        /// @param[in,out] p_out Destination archive member.
        void serialize(archive::Writer &p_out) const override;

        /// Restores InstanceDefinition from its saved fields.
        /// @param[in,out] p_in Archive member positioned at this record.
        /// @return Restored inputs without derived data.
        static std::shared_ptr<const InstanceDefinition> deserialize(archive::Reader &p_in);

    private:
        /// @return Model sharing this frozen snapshot.
        std::shared_ptr<Instance> _create_component() const;
        friend class Assembly;
    };

    /// Placement inputs preparing independent calculations for one shared reference mesh.
    class Instance final : public AssemblyMember, public EnergyProvider, public std::enable_shared_from_this<Instance>
    {
    public:
        using Model = Instance;                ///< Concrete model.
        using Definition = InstanceDefinition; ///< Persistent inputs.
        using Parameters = InstanceParameters; ///< Component inputs.

        /// Shares immutable model inputs and transfers prepared tensors to the selected device.
        /// @param[in] p_device Target calculation device.
        /// @return Local component with independent writable state.
        std::shared_ptr<Instance> shallow_copy(torch::Device p_device) const;

        /// Prepares calculation fields from the current CPU parameters.
        void prepare() override;

        /// Places all reference nodes or a selection of part-local rows in the assembly frame.
        /// @param[in] p_indices Optional flat node indices on the instance device, in the desired order.
        /// @return Placed coordinates [node,3], including promoted nodes.
        torch::Tensor get_nodes(const torch::Tensor &p_indices = {}) const;

        /// Expands selected part-local node rows to the full displacement indices of this placement.
        /// @param[in] p_indices Flat node indices in the part.
        /// @return Flat assembly indices in node-major XYZ order.
        torch::Tensor get_node_rgc_indices(const torch::Tensor &p_indices) const;

        /// Maps this instance's full displacements into the shared part reference frame.
        ///
        /// @param[in] p_rgc Full displacement vector on the calculation device, float64.
        /// @return Flat part-local displacements retaining displacement and placement graphs.
        torch::Tensor get_local_displacement(const torch::Tensor &p_rgc) const;

        /// Restricts the global mask to this placement before activating the selected part surface.
        ///
        /// @param[in] p_name Part surface selected by a load.
        /// @param[in,out] p_mask Assembly coordinate mask.
        void set_surface_dofs(const std::string &p_name, std::span<uint8_t> p_mask) const;

        /// Lets each element activate its node components within this instance's slice of the assembly mask.
        ///
        /// @param[in,out] p_mask CPU mask of independent coordinates.
        void set_required_DoFs(std::span<uint8_t> p_mask) const override;

        /// Reads the source part name and initial placement recorded for this instance.
        ///
        /// @return Borrowed persistent inputs retained by the model.
        const Definition &get_definition() const override { return *this->m_definition; }

        /// Copies the frozen parameters into independent CPU storage.
        ///
        /// @return Independent input parameters retaining autograd history.
        Parameters get_parameters() const { return this->m_definition->m_parameters.clone(); }

        /// Borrows the source part resolved by the assembly.
        ///
        /// @return Source model borrowed while the parent assembly is alive.
        /// @throws c10::Error If the assembly has expired or this instance is standalone.
        const Part &get_part() const;

        /// @param[in] p_name Element block in the source part.
        /// @return Independent copy of the assembly RGC indices in local element order.
        ElementDofs get_element_rgc_indices(const std::string &p_name) const;

        /// @param[in] p_name Element block in the source part.
        /// @return Direct GC indices in local element order, with -1 for eliminated coordinates.
        ElementDofs get_element_gc_indices(const std::string &p_name) const;

        /// Locks the part referenced by this placement for the duration of a calculation.
        ///
        /// @return Read-only reference calculations.
        /// @throws c10::Error If the part snapshot has expired.
        std::shared_ptr<const Part> get_shared_part() const;

        /// Copies the initialized reference placement rotation.
        ///
        /// @return Independent rotation matrix [3,3], retaining the placement input graph.
        torch::Tensor get_rotation_matrix() const;

        /// Copies the initialized reference placement translation.
        ///
        /// @return Independent translation [3], retaining the placement input graph.
        torch::Tensor get_translation() const;

        /// Transforms displacements to the part frame and sums strain energy over all element blocks.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @return Scalar component potential energy retaining its design-input graph.
        torch::Tensor get_potential_energy(const torch::Tensor &p_rgc) const override;

        /// Rotates part-local internal forces into the assembly frame and offsets the rows for this placement.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @return Unassembled force indices and values in full coordinates.
        ForceContribution get_force(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, false).m_force;
        }

        /// Transforms each block's forces and tangent to global axes and applies this instance's RGC offset.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @return Force entries and COO tangent coefficients from the same configuration.
        ForceAndTangent get_force_and_tangent(const torch::Tensor &p_rgc) const override
        {
            return this->_evaluate(p_rgc, true);
        }

    private:
        std::shared_ptr<const InstanceDefinition> m_definition; ///< Retained topology.
        std::weak_ptr<const Part> m_part;                       ///< Shared mesh of this placement.
        std::shared_ptr<const CoordinateLayout> m_layout;       ///< Shared numbering for local element queries.

        torch::Tensor m_rotation_matrix; ///< Reference placement rotation [3,3].
        torch::Tensor m_translation;     ///< Reference placement translation [3].

        /// Creates an empty destination for shallow_copy().
        Instance() = default;

        /// Copies the initial placement before the assembly binds the part and coordinate layout.
        ///
        /// @param[in] p_definition Registered part name and initial placement.
        explicit Instance(std::shared_ptr<const InstanceDefinition> p_definition);

        /// Counts the translations of all model nodes, including midside nodes added by promotion.
        ///
        /// @return Three full coordinates per node in the shared part.
        uint64_t _get_required_rgc_dofs() const override;

        /// Evaluates force and the optional consistent tangent at one configuration.
        ///
        /// @param[in] p_rgc Flat full displacement vector on the calculation device, float64.
        /// @param[in] p_tangent Whether to evaluate the consistent tangent along with the force.
        /// @return Force entries and an optional consistent COO tangent.
        ForceAndTangent _evaluate(const torch::Tensor &p_rgc, bool p_tangent) const;

        friend struct InstanceDefinition;
        friend class Assembly;
    };
} // namespace torchfea
