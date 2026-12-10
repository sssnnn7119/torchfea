#pragma once
#include "model/assembly.h"
#include "model/work_condition.h"

namespace torchfea
{
    /// Global residual and COO tangent of the same configuration.
    struct System
    {
        torch::Tensor m_force;    ///< Flat equilibrium residual.
        torch::Tensor m_indices;  ///< Row and column indices [2,nnz].
        torch::Tensor m_values;   ///< Tangent values [nnz].
    };
    /// Owns the resolved components, geometry and coordinate layout of one analysis.
    class Assembler final
    {
    public:
        /// Rebuilds geometry, component caches and numbering from current definitions.
        void update();
        /// @param[in] p_start Parent condition, null for the root.
        /// @param[in] p_target Target condition with a value for each load.
        /// @param[in] p_alpha Absolute continuation fraction.
        void apply(const WorkCondition *p_start, const WorkCondition &p_target, double p_alpha);
        /// @param[in] p_name Registered instance name.
        /// @return Half-open offsets in full coordinates.
        std::pair<int64_t, int64_t> rgc_slice(const std::string &p_name) const;
        /// @param[in] p_name Registered instance name.
        /// @return Runtime instance.
        const Instance &instance(const std::string &p_name) const;
        /// @param[in] p_name Registered part name.
        /// @return Referenced mesh.
        const Part &part(const std::string &p_name) const;
        /// @param[in] p_name Registered reference point name.
        /// @return Resolved six-coordinate reference point.
        const ReferencePoint &reference_point(const std::string &p_name) const;
        /// @return Runtime tensor device.
        torch::Device device() const
        {
            return this->m_device;
        }
        /// @return Generation of the coordinate layout and geometry.
        uint64_t revision() const
        {
            return this->m_revision;
        }
        /// @return Zero initial reduced coordinates.
        torch::Tensor initial_gc() const;
        /// @param[in] p_gc Reduced displacements.
        /// @return All displacements with prescribed zeros inserted.
        torch::Tensor gc_to_rgc(const torch::Tensor &p_gc) const;
        /// @param[in] p_gc Reduced displacements.
        /// @return Full internal minus external force, including reactions.
        torch::Tensor assemble_rgc_force(const torch::Tensor &p_gc) const;
        /// @param[in] p_gc Reduced displacements.
        /// @return Residual on independent components.
        torch::Tensor assemble_gc_force(const torch::Tensor &p_gc) const;
        /// @param[in] p_gc Reduced displacements.
        /// @return Full residual and tangent.
        System assemble_rgc_system(const torch::Tensor &p_gc) const;
        /// @param[in] p_gc Reduced displacements.
        /// @return Reduced residual and tangent.
        System assemble_gc_system(const torch::Tensor &p_gc) const;
        /// @param[in] p_gc Reduced displacements.
        /// @return Internal energy minus external load potential.
        torch::Tensor total_potential_energy(const torch::Tensor &p_gc) const;

    private:
        friend class Assembly;
        std::shared_ptr<const Assembly> m_assembly;            ///< Source of definitions.
        std::map<std::string, std::shared_ptr<Part>> m_parts;  ///< Shared source meshes.
        torch::Device m_device;                                ///< Computation device.
        struct Runtime
        {
            std::map<std::string, Instance> m_instances;                  ///< Resolved placements.
            std::map<std::string, std::unique_ptr<BaseLoad>> m_loads;     ///< Resolved loads.
            std::map<std::string, ReferencePoint> m_points;               ///< Resolved reference points.
            std::vector<std::unique_ptr<BaseConstraint>> m_constraints;   ///< Kinematic execution order.
            std::vector<std::unique_ptr<BaseBoundary>> m_boundaries;      ///< Resolved boundary masks.
            std::map<std::string, std::pair<int64_t, int64_t>> m_slices;  ///< Full coordinate ranges.
            torch::Tensor m_fixed;    ///< Explicitly prescribed full coordinates.
            torch::Tensor m_free;     ///< Free full-coordinate indices.
            torch::Tensor m_inverse;  ///< Full-to-reduced index, -1 for fixed components.
        };
        uint64_t m_revision = 0;  ///< Incremented after a successful geometry update.
        Runtime m_runtime;        ///< Independent geometry and equation layout.
        Assembler(std::shared_ptr<const Assembly> p_assembly,
                  std::map<std::string, std::shared_ptr<Part>> p_parts,
                  torch::Device p_device);
        void _build();
        System _assemble(const torch::Tensor &p_gc, bool p_tangent) const;
    };
}  // namespace torchfea
