#pragma once
#include "model/loads/base.h"
namespace torchfea
{
    /// Integrates a uniform three-component force density over a solid block.
    class BodyForce final : public ContinuousLoad
    {
      public:
        /// Stores the instance, element and prescribed force density.
        /// @param[in] instance_name Registered instance name.
        /// @param[in] element_name Element block name on the instance's part.
        /// @param[in] force_density Three prescribed Cartesian density components.
        BodyForce(std::string instance_name, std::string element_name, Tensor force_density);

        /// Identifies this load when exported or queried through the C interface.
        /// @return Body force load kind.
        LoadKind kind() const override { return LoadKind::body_force; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<BodyForce>(*this); }

        /// Checks that the selected solid block belongs to the placed mesh.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Marks the Cartesian DOFs of the loaded cells.
        /// @param[in] p_part Placed mesh with named element blocks.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;

        /// Initializes this load using the placed assembly.
        /// @param[in] p_assembly Analysis supplying the mesh and reference coordinates.
        void initialize(const Assembly &p_assembly) override;

        /// Returns the constant body-force residual.
        /// @param[in] RGC Current redundant displacements and rotations, unused for this load.
        /// @param[in] if_onlyforce Omits the tangent when true.
        /// @return Signed residual entries indexed in the full RGC layout.
        std::vector<Tensor> _get_stiffness(at::TensorList RGC, bool if_onlyforce) const override;
        /// Evaluates the body-force potential at the displaced solid nodes.
        /// @param[in] RGC Current redundant displacements and rotations.
        /// @return Scalar potential of the loaded block.
        Tensor _get_potential_energy(at::TensorList RGC) const override;

      private:
        std::string _instance_name; ///< Registered instance name.
        std::string _element_name; ///< Loaded element block name.
        /// Stores signed volume integrals of the shape functions in cell and local node order.
        Tensor m_nodal_weights;
        int64_t _instance_RGC_index = -1; ///< Coordinate block of the loaded instance.
        Tensor _pdU_indices; ///< Assembly indices of the integrated force components.
        Tensor m_local_dofs; ///< Local indices in the loaded instance's coordinate field.
        Tensor m_reference_positions; ///< Loaded reference coordinates in the same flat order.

        /// Collects the persistent fields of this load.
        /// @return Prescribed parameters and target fields keyed by name.
        Fields _serialize() const override;
    };
} // namespace torchfea
