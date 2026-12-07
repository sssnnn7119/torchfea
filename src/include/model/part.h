#pragma once
#include "model/elements/base.h"
#include "model/obj_base.h"
#include "model/elements/material_region.h"
namespace torchfea
{
    class Assembly;
    class AssemblyAnalysis;

    /// Owns local solid elements and initializes the integration data shared by instances.
    class Part
    {
      public:
        /// Stores the local reference positions of a part.
        /// @param[in] nodes Reference coordinates in local node order.
        explicit Part(Tensor nodes);
        /// Adds a local element block with its assigned material.
        /// @param[in] p_block Element definition with local zero-based connectivity.
        /// @param[in] p_region Optional material assignment in local element order.
        void add_element(ElementBlock p_block, std::optional<MaterialRegion> p_region = {});
        /// Initializes the element blocks and their local sparse indices.
        /// @param[in] p_with_tangent Whether to prepare the tangent indices.
        void initialize(bool p_with_tangent = true);
        /// Integrates the strain energy of the part's elements.
        /// @param[in] RGC Cartesian displacements in this part's node order.
        /// @param[in] rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @return Scalar strain energy.
        Tensor potential_energy(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix = {}) const;
        /// Assembles the internal force vector of the part's elements.
        /// @param[in] RGC Cartesian displacements in this part's node order.
        /// @param[in] rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @return Local residual indices and values.
        std::vector<Tensor> structural_force(const Tensor &RGC,
                                            const std::optional<Tensor> &rotation_matrix = {}) const;
        /// Assembles the internal force and sparse tangent in local coordinate order.
        /// @param[in] RGC Cartesian displacements in this part's node order.
        /// @param[in] rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @return Residual indices and values followed by the COO tangent.
        std::vector<Tensor> structural_stiffness(const Tensor &RGC,
                                                const std::optional<Tensor> &rotation_matrix = {}) const;

      private:
        /// Integrates the local internal forces and the requested tangent.
        /// @param[in] RGC Cartesian displacements in this part's node order.
        /// @param[in] rotation_matrix Rotation from part coordinates into the instance's frame.
        /// @param[in] if_onlyforce Omits the tangent when true.
        /// @return Local force indices and values followed by the optional COO tangent.
        std::vector<Tensor> structural_stiffness(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix,
                                                bool if_onlyforce) const;

        Tensor nodes; ///< Reference coordinates in local node order.
        std::vector<std::pair<ElementBlock, std::optional<MaterialRegion>>> m_element_blocks;
        std::vector<std::shared_ptr<const BaseElement>> elems; ///< Initialized element blocks with their materials.
    };

    /// Places a part's contributions in the assembly's redundant coordinates.
    class Instance : public BaseObj
    {
        friend class Assembly;
        friend class AssemblyAnalysis;

      public:
        /// Stores the part name and the instance's rigid placement.
        /// @param[in] part_name Registered name of the source part.
        /// @param[in] translation Optional Cartesian translation.
        /// @param[in] rotation Optional exponential-map rotation.
        Instance(std::string part_name, std::optional<Tensor> translation = {}, std::optional<Tensor> rotation = {});
        /// Returns the strain energy of the placed solid elements.
        /// @param[in] RGC Redundant coordinate fields in assembly order on the execution device.
        /// @return Scalar internal potential energy.
        Tensor potential_energy(at::TensorList RGC) const;
        /// Returns the first and second derivatives of the strain energy in the full RGC layout.
        /// @param[in] RGC Redundant coordinate fields in assembly order on the execution device.
        /// @param[in] if_onlyforce Omits tangent stiffness when true.
        /// @return Residual indices and values, followed by COO tangent indices and values when requested.
        std::vector<Tensor> structural_stiffness(at::TensorList RGC, bool if_onlyforce = false) const;

      private:
        /// Places the part's reference nodes in the assembly coordinate frame.
        /// @param[in] p_nodes Local reference nodes of the source part.
        /// @return Placed reference nodes, retaining placement and geometry derivatives.
        Tensor nodes(const Tensor &p_nodes) const;

        /// Links the initialized part and records the instance's RGC location.
        /// @param[in] p_part Part initialized in its local reference frame.
        /// @param[in] RGC_index Index of this instance's coordinate block.
        /// @param[in] p_first_node Offset of the first node in the placed mesh.
        /// @param[in] p_reference Tensor supplying the shape and device for this instance's coordinates.
        void initialize(std::shared_ptr<const Part> p_part, int64_t RGC_index, int64_t p_first_node,
                        const Tensor &p_reference);

        std::string part_name; ///< Name of the source part in the assembly.
        std::optional<Tensor> _translation; ///< Cartesian translation from the part origin.
        std::optional<Tensor> _rotation; ///< Exponential-map rotation of the part axes.
        std::optional<Tensor> rotation_matrix; ///< Rotation from part axes into the placed frame.
        std::shared_ptr<const Part> part; ///< Initialized local part shared by instances.
    };
} // namespace torchfea
