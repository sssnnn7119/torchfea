#pragma once
#include "model/obj_base.h"
#include "utils/tensor.h"

namespace torchfea
{
    class Assembly;

    /// Removes prescribed components from the independent coordinate layout.
    class BaseBoundary : public BaseObj
    {
        friend class DefinitionFields;

      public:
        /// Copies the boundary definition and its resolved coordinate selection.
        /// @return Independently owned boundary.
        virtual std::unique_ptr<BaseBoundary> clone() const = 0;

        /// Clears the constrained coordinates in a copy of their RGC block.
        /// @param[in] p_RGC Redundant displacement blocks in assembly order.
        /// @return Coordinates with the prescribed components set to zero.
        std::vector<Tensor> modify_RGC(std::vector<Tensor> p_RGC) const override;

        /// Marks the constrained components as dependent.
        /// @param[in] p_RGC_remain_index Retained-coordinate masks in assembly order.
        /// @return Updated masks.
        std::vector<Tensor> set_required_DoFs(std::vector<Tensor> p_RGC_remain_index) const override;

        /// Contributes the prescribed components to the placed assembly reduction.
        /// @param[in] p_assembly Assembly providing the target's placed indices.
        /// @param[in,out] p_nodes Component masks in mesh order.
        /// @param[in,out] p_reference_points Component masks in reference-point order.
        virtual void apply(const Assembly &p_assembly, std::vector<int> &p_nodes,
                           std::vector<int> &p_reference_points) const = 0;

        /// Saves the component selection together with the common object fields.
        /// @return Persistent fields of the boundary.
        Fields _serialize() const override;

      protected:
        std::vector<int64_t> m_indexDoF; ///< Selected components on each target.
        int64_t m_constraint_index = -1; ///< Index of the target in the assembly's RGC list.
        std::optional<Tensor> m_index_nodes; ///< Local node rows for an instance boundary.

        /// Stores and validates the constrained component indices.
        /// @param[in] p_indexDoF Selected Cartesian or reference-point components.
        /// @param[in] p_component_count Number of components on the target.
        BaseBoundary(std::vector<int64_t> p_indexDoF, int64_t p_component_count);

        /// Returns the component selection as a mask for native assembly reduction.
        /// @return Bitmask in component order.
        int component_mask() const;

        /// Clears the same component selection in a displacement or retained-DOF block.
        /// @param[in,out] p_block Coordinates or boolean mask of the boundary target.
        void clear_components(Tensor p_block) const;
    };
} // namespace torchfea
