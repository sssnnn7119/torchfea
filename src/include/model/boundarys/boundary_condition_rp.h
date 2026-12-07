#pragma once
#include "model/boundarys/base.h"

namespace torchfea
{
    class Assembly;

    /// Prescribes zero translation or rotation components at a reference point.
    class Boundary_Condition_RP final : public BaseBoundary
    {
      public:
        /// Creates a boundary on the named reference point.
        /// @param[in] rp_name Reference point to constrain.
        /// @param[in] indexDoF Translation and rotation components to fix.
        Boundary_Condition_RP(std::string rp_name, std::vector<int64_t> indexDoF = {0, 1, 2, 3, 4, 5});

        /// Creates a boundary for an indexed, optionally unnamed reference point from the C API.
        /// @param[in] p_reference_index Reference point's position in the placed assembly.
        /// @param[in] indexDoF Translation and rotation components to fix.
        Boundary_Condition_RP(int64_t p_reference_index, std::vector<int64_t> indexDoF);

        /// Resolves the reference point's RGC block.
        /// @param[in] assembly Assembly with initialized reference-point coordinate indices.
        void initialize(const Assembly &assembly) override;

        /// Contributes the selected components to the placed mesh reduction.
        /// @param[in] assembly Assembly providing reference points in coordinate order.
        /// @param[in,out] p_nodes Component masks in mesh order.
        /// @param[in,out] p_reference_points Component masks in reference-point order.
        void apply(const Assembly &assembly, std::vector<int> &p_nodes,
                   std::vector<int> &p_reference_points) const override;

        /// Saves the named reference point together with the component selection.
        /// @return Persistent fields of the boundary.
        std::map<std::string, c10::IValue> _serialize() const override;

      private:
        std::string rp_name; ///< Reference point to constrain.
        std::optional<int64_t> m_reference_index; ///< Explicit index supplied by the C API.
    };
} // namespace torchfea
