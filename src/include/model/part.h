#pragma once
#include "model/elements/base.h"
#include "model/obj_base.h"
#include "model/elements/material_region.h"
namespace torchfea
{
    class Assembly;

    /// Owns local solid elements and initializes the integration data shared by instances.
    class Part : public Serializable
    {
        friend class Instance;

      public:
        /// Returns the object's persistent model fields.
        Fields _serialize() const override;
        /// Stores the local reference positions of a part.
        /// @param[in] p_nodes Reference coordinates in local node order.
        explicit Part(Tensor p_nodes);
        /// Adds a local element block with its assigned material.
        /// @param[in] p_block Element definition with local zero-based connectivity.
        /// @param[in] p_region Optional material assignment in local element order.
        void add_element(ElementBlock p_block, std::optional<MaterialRegion> p_region = {});
        /// Initializes the element blocks and their local sparse indices.
        /// @param[in] p_with_tangent Whether to prepare the tangent indices.
        void initialize(bool p_with_tangent = true);
        /// Integrates the strain energy of the part's elements.
        /// @param[in] p_RGC Cartesian displacements in this part's node order.
        /// @param[in] p_rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @return Scalar strain energy.
        Tensor potential_energy(const Tensor &p_RGC, const std::optional<Tensor> &p_rotation_matrix = {}) const;
        /// Assembles the internal force vector of the part's elements.
        /// @param[in] p_RGC Cartesian displacements in this part's node order.
        /// @param[in] p_rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @return Local residual indices and values.
        std::vector<Tensor> structural_force(const Tensor &p_RGC,
                                            const std::optional<Tensor> &p_rotation_matrix = {}) const;
        /// Assembles the internal force and sparse tangent in local coordinate order.
        /// @param[in] p_RGC Cartesian displacements in this part's node order.
        /// @param[in] p_rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @return Residual indices and values followed by the COO tangent.
        std::vector<Tensor> structural_stiffness(const Tensor &p_RGC,
                                                const std::optional<Tensor> &p_rotation_matrix = {}) const;

      private:
        Tensor m_nodes; ///< Reference coordinates in local node order.
        std::vector<std::pair<ElementBlock, std::optional<MaterialRegion>>> m_element_blocks;
        std::vector<std::shared_ptr<const BaseElement>> m_elems; ///< Initialized element blocks with their materials.

        /// Integrates the local internal forces and the requested tangent.
        /// @param[in] p_RGC Cartesian displacements in this part's node order.
        /// @param[in] p_rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Local force indices and values followed by the optional COO tangent.
        std::vector<Tensor> structural_stiffness(const Tensor &p_RGC, const std::optional<Tensor> &p_rotation_matrix,
                                                bool p_if_onlyforce) const;
    };

    /// Places a part's contributions in the assembly's redundant coordinates.
    class Instance : public BaseObj
    {
        friend class Assembly;

      public:
        /// Stores the part name and the instance's rigid placement.
        /// @param[in] p_part_name Registered name of the source part.
        /// @param[in] p_translation Optional Cartesian translation.
        /// @param[in] p_rotation Optional exponential-map rotation.
        Instance(std::string p_part_name, std::optional<Tensor> p_translation = {}, std::optional<Tensor> p_rotation = {});
        /// Returns the strain energy of the placed solid elements.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order on the execution device.
        /// @return Scalar internal potential energy.
        Tensor potential_energy(at::TensorList p_RGC) const;
        /// Returns the first and second derivatives of the strain energy in the full RGC layout.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order on the execution device.
        /// @param[in] p_if_onlyforce Omits tangent stiffness when true.
        /// @return Residual indices and values, followed by COO tangent indices and values when requested.
        std::vector<Tensor> structural_stiffness(at::TensorList p_RGC, bool p_if_onlyforce = false) const;

      private:
        std::string m_part_name; ///< Name of the source part in the assembly.
        std::optional<Tensor> m_translation; ///< Cartesian translation from the part origin.
        std::optional<Tensor> m_rotation; ///< Exponential-map rotation of the part axes.
        std::optional<Tensor> m_rotation_matrix; ///< Rotation from part axes into the placed frame.
        std::shared_ptr<const Part> m_part; ///< Initialized local part shared by instances.

        /// Places the part's reference nodes in the assembly coordinate frame.
        /// @param[in] p_nodes Local reference nodes of the source part.
        /// @return Placed reference nodes, retaining placement and geometry derivatives.
        Tensor nodes(const Tensor &p_nodes) const;

        /// Links the initialized part and records the instance's RGC location.
        /// @param[in] p_part Part initialized in its local reference frame.
        /// @param[in] p_RGC_index Index of this instance's coordinate block.
        /// @param[in] p_first_node Offset of the first node in the placed mesh.
        void initialize(std::shared_ptr<const Part> p_part, int64_t p_RGC_index, int64_t p_first_node);
    };
} // namespace torchfea
