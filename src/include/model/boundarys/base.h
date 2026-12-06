#pragma once
#include "model/obj_base.h"
#include <string>
#include <vector>

namespace torchfea
{
    struct Instance;

    /// Stores the target and component mask exchanged by the C ABI and model archive.
    struct BoundaryDefinition
    {
        std::string m_instance, m_node_set, m_name;
        int m_axes = 7;
        int m_reference = -1;
    };

    /// Masks Cartesian node components and reference-point components independently.
    struct FixedComponents
    {
        std::vector<int> m_nodes, m_reference_points;
    };

    /// Removes selected coordinates from the independent assembly layout.
    class BaseBoundary : public BaseObject
    {
      public:
        /// Checks the target and component mask of a boundary definition.
        /// @param[in] p_boundary Boundary exchanged by the caller or archive.
        /// @param[in] p_instance Placed instance with named node sets.
        /// @param[in] p_reference_count Number of registered reference points.
        void validate(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                      size_t p_reference_count) const;
        /// Applies the constraint mask to the selected coordinates.
        /// @param[in] p_boundary Boundary exchanged by the caller or archive.
        /// @param[in] p_instance Placed instance with named node sets.
        /// @param[in,out] p_fixed Accumulated masks for all active boundary conditions.
        virtual void apply(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                           FixedComponents &p_fixed) const = 0;

      private:
        /// Checks that the target exists in the numerical model.
        /// @param[in] p_boundary Boundary exchanged by the caller or archive.
        /// @param[in] p_instance Placed instance with named node sets.
        /// @param[in] p_reference_count Number of registered reference points.
        virtual void validate_target(const BoundaryDefinition &p_boundary, const Instance &p_instance,
                                     size_t p_reference_count) const = 0;
        /// Returns the bit mask of all supported components of the boundary target.
        virtual int component_mask() const = 0;
    };

    /// Selects the boundary type corresponding to a stored target.
    /// @param[in] p_boundary Boundary exchanged by the caller or archive.
    /// @return Program-lifetime boundary implementation.
    const BaseBoundary &boundary_model(const BoundaryDefinition &p_boundary);
    /// Combines the masks contributed by the registered boundary conditions.
    /// @param[in] p_instance Placed nodes and named sets.
    /// @param[in] p_boundaries Boundaries active in the numerical model.
    /// @param[in] p_reference_count Number of registered reference points.
    /// @return Fixed component masks in mesh and reference-point order.
    FixedComponents fixed_components(const Instance &p_instance,
                                     const std::vector<BoundaryDefinition> &p_boundaries,
                                     size_t p_reference_count);
} // namespace torchfea
