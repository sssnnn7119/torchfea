#pragma once
#include "model/boundarys/base.h"

namespace torchfea
{
    class Assembly;

    /// Prescribes zero translation or rotation components at a reference point.
    class Boundary_Condition_RP final : public BaseBoundary
    {
      public:
        /// Copies the boundary with its resolved coordinate selection.
        /// @return Independently owned boundary.
        std::unique_ptr<BaseBoundary> clone() const override { return std::make_unique<Boundary_Condition_RP>(*this); }

        /// Creates a boundary on the named reference point.
        /// @param[in] p_rp_name Reference point to constrain.
        /// @param[in] p_indexDoF Translation and rotation components to fix.
        Boundary_Condition_RP(std::string p_rp_name, std::vector<int64_t> p_indexDoF = {0, 1, 2, 3, 4, 5});

        /// Creates a boundary for an indexed, optionally unnamed reference point from the C API.
        /// @param[in] p_reference_index Reference point's position in the placed assembly.
        /// @param[in] p_indexDoF Translation and rotation components to fix.
        Boundary_Condition_RP(int64_t p_reference_index, std::vector<int64_t> p_indexDoF);

        /// Resolves the reference point's RGC block.
        /// @param[in] p_assembly Assembly with initialized reference-point coordinate indices.
        void initialize(const Assembly &p_assembly) override;

        /// Contributes the selected components to the placed mesh reduction.
        /// @param[in] p_assembly Assembly providing reference points in coordinate order.
        /// @param[in,out] p_nodes Component masks in mesh order.
        /// @param[in,out] p_reference_points Component masks in reference-point order.
        void apply(const Assembly &p_assembly, std::vector<int> &p_nodes,
                   std::vector<int> &p_reference_points) const override;

        /// Saves the named reference point together with the component selection.
        /// @return Persistent fields of the boundary.
        Fields _serialize() const override;

      private:
        std::string m_rp_name; ///< Reference point to constrain.
        std::optional<int64_t> m_reference_index; ///< Explicit index supplied by the C API.
    };
} // namespace torchfea
