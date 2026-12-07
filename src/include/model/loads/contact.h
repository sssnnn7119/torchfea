#pragma once
#include "model/elements/dimension3/surfaces/basesurface.h"
#include "model/loads/base.h"

namespace torchfea
{
    /// Integrates the Gaussian-pair penalty on two named contact surfaces.
    class ContactBase : public BaseLoad
    {
      public:
        /// Validates both named contact surfaces.
        /// @param[in] p_part Placed mesh with its named surface tables.
        /// @param[in] p_reference_count Number of reference points.
        void validate_target(const PlacedMesh &p_part, size_t p_reference_count) const override;
        /// Activates the Cartesian components of the participating surface nodes.
        /// @param[in] p_part Placed mesh with its named surface tables.
        /// @param[in,out] p_active Markers in full RGC order.
        void mark_dofs(const PlacedMesh &p_part, std::vector<bool> &p_active) const override;
        /// Prepares reference geometry and RGC indices for both surfaces.
        /// @param[in] assembly Analysis providing the placed shapes and coordinate layout.
        void initialize(const Assembly &assembly) override;
        /// Collects the contact parameters and persistent selection fields.
        /// @return Named attributes used to restore the interaction.
        Fields _serialize() const override;

      protected:
        std::string surface_name1, surface_name2; ///< Named contact regions.
        std::string instance_name1, instance_name2; ///< Placements owning the contact regions.
        bool is_self_contact = false; ///< Whether to search pairs within one surface.
        std::optional<BaseSurface> surface_element1, surface_element2; ///< Initialized surface integration data.
        Tensor m_initial1, m_initial2; ///< Reference coordinates of the parent meshes.

        /// Stores the penalty coefficients and the contact search and integration limits.
        /// @param[in] parameters Six penalty coefficients in their prescribed order.
        /// @param[in] mesh_size Extra margin in the midpoint search radius.
        /// @param[in] pair_batch_size Maximum element pairs per derivative batch.
        ContactBase(Tensor parameters, double mesh_size, int64_t pair_batch_size);
        /// Finds Gaussian-centroid pairs within the configured search radius.
        /// @param[in] y1 Current first surface's parent coordinates.
        /// @param[in] y2 Current second surface's parent coordinates.
        /// @param[in] max_search_length_ratio Scale on the distance cutoff.
        /// @return Candidate element pairs of shape [2, pair_count].
        virtual Tensor _filter_point_pairs(const Tensor &y1, const Tensor &y2,
                                           double max_search_length_ratio = 1.5) const;
        /// Computes the bounded number of element pairs for value-only integration.
        /// @return Maximum pair count per value batch.
        int64_t _value_batch_size() const;

      private:
        double mesh_size; ///< Margin added to the midpoint search radius.
        int64_t pair_batch_size; ///< Configured maximum pairs per differentiation batch.
        int64_t m_RGC_index1 = -1, m_RGC_index2 = -1; ///< Redundant blocks of the parent meshes.
        int64_t m_start1 = 0, m_start2 = 0; ///< Flattened RGC offsets of the parent meshes.

        struct _SurfaceValues
        {
            Tensor position; ///< Cartesian positions in quadrature and element order.
            Tensor normal; ///< Unit normals in the same order.
        };

        struct _PairValues
        {
            Tensor delta, normal1, normal2;
            Tensor distance, angle_step, distance_step;
            Tensor f, g, h, weight;
        };

        /// Returns the undeformed area weights at the surface quadrature points.
        /// @return First and second surface weights in quadrature and element order.
        std::array<Tensor, 2> _reference_weights() const;
        /// Computes the bounded number of element pairs for differentiation.
        /// @return Maximum pair count per derivative batch.
        int64_t _batch_size() const;
        /// Selects the deformed parent geometries and candidate element pairs.
        /// @param[in] RGC Redundant coordinate fields in assembly order.
        /// @return Deformed first and second geometries and candidate pairs.
        std::tuple<Tensor, Tensor, Tensor> _configuration(at::TensorList RGC) const;
        /// Keeps the element pairs whose integrated penalty exceeds the activation cutoff.
        /// @param[in] y1 Deformed first parent coordinates.
        /// @param[in] y2 Deformed second parent coordinates.
        /// @param[in] pairs Candidate element pairs.
        /// @param[in] weights Reference quadrature weights of both surfaces.
        /// @return Active pairs in the same element index order.
        Tensor _active_pairs(const Tensor &y1, const Tensor &y2, const Tensor &pairs,
                             const std::array<Tensor, 2> &weights) const;

        /// Evaluates positions and unit normals at the requested quadrature points.
        /// @param[in] surface Surface integration data.
        /// @param[in] nodes Current parent coordinates.
        /// @param[in] elements Optional subset of the integration faces.
        /// @return Quadrature positions and unit normals.
        static _SurfaceValues _surface_values(const BaseSurface &surface, const Tensor &nodes,
                                              const Tensor &elements = {});
        /// Computes the Jacobian of positions and normals and the Hessian of unit normals.
        /// @param[in] surface Surface integration data.
        /// @param[in] nodes Current parent coordinates.
        /// @param[in] elements Faces indexed for this derivative batch.
        /// @param[in] second Whether to compute the Hessian.
        /// @return Jacobian of positions and normals, and optional Hessian of normals.
        static std::pair<Tensor, Tensor> _surface_derivatives(const BaseSurface &surface, const Tensor &nodes,
                                                              const Tensor &elements, bool second);
        /// Evaluates the contact penalty factors for the supplied element pairs.
        /// @param[in] first First surface's quadrature positions and unit normals.
        /// @param[in] second Second surface's quadrature positions and unit normals.
        /// @param[in] pairs Indices in the full surface element tables.
        /// @param[in] parameters Six contact penalty coefficients.
        /// @param[in] weights Reference quadrature weights of both surfaces.
        /// @param[in] value_pairs Optional indices into the subset of geometry.
        /// @return Penalty factors and reference integration weights.
        static _PairValues _pair_values(const _SurfaceValues &first, const _SurfaceValues &second, const Tensor &pairs,
                                        const Tensor &parameters, const std::array<Tensor, 2> &weights,
                                        const Tensor &value_pairs = {});
        /// Differentiates the penalty through the positions and unit normals.
        /// @param[in] value Penalty factors at the candidate quadrature pairs.
        /// @param[in] parameters Six contact penalty coefficients.
        /// @param[in] second Whether to compute the Hessian.
        /// @return Penalty gradient and optional Hessian with respect to the pair geometry.
        static std::pair<Tensor, Tensor> _pair_derivatives(const _PairValues &value, const Tensor &parameters,
                                                           bool second);

        /// Computes nodal forces and tangent blocks for one batch of active element pairs.
        /// @param[in] surfaces Contact surface connectivity and interpolation.
        /// @param[in] y1 Deformed first parent coordinates.
        /// @param[in] y2 Deformed second parent coordinates.
        /// @param[in] pairs Active element pairs.
        /// @param[in] parameters Six contact penalty coefficients.
        /// @param[in] weights Reference quadrature weights of both surfaces.
        /// @param[in] second_order Whether to compute the tangent blocks.
        /// @return Endpoint forces followed by the optional tangent blocks.
        static std::vector<Tensor> _batch_values(const std::array<BaseSurface, 2> &surfaces,
                                                  const Tensor &y1, const Tensor &y2, const Tensor &pairs,
                                                  const Tensor &parameters, const std::array<Tensor, 2> &weights,
                                                  bool second_order);
        /// Computes the penalty work of one batch using precomputed surface geometry.
        /// @param[in] first First surface's quadrature positions and unit normals.
        /// @param[in] second Second surface's quadrature positions and unit normals.
        /// @param[in] pairs Candidate element pairs.
        /// @param[in] parameters Six contact penalty coefficients.
        /// @param[in] weights Reference quadrature weights of both surfaces.
        /// @return Integrated penalty work.
        static Tensor _energy_values(const _SurfaceValues &first, const _SurfaceValues &second,
                                     const Tensor &pairs, const Tensor &parameters,
                                     const std::array<Tensor, 2> &weights);

        /// Computes the work of all candidate contact pairs.
        /// @param[in] RGC Redundant coordinate fields in assembly order.
        /// @return Negative integrated penalty energy.
        Tensor _get_potential_energy(at::TensorList RGC) const override;
        /// Assembles the active contact forces and optional tangent in COO order.
        /// @param[in] RGC Redundant coordinate fields in assembly order.
        /// @param[in] if_onlyforce Omits the tangent when true.
        /// @return Force indices and values followed by optional tangent indices and values.
        std::vector<Tensor> _get_stiffness(at::TensorList RGC, bool if_onlyforce) const override;
    };

    /// Applies contact between two named surfaces.
    class Contact final : public ContactBase
    {
      public:
        /// Selects both placements and surfaces for cross contact.
        /// @param[in] instance_name1 First placement name.
        /// @param[in] instance_name2 Second placement name.
        /// @param[in] surface_name1 First surface name.
        /// @param[in] surface_name2 Second surface name.
        /// @param[in] parameters Six contact penalty coefficients.
        /// @param[in] mesh_size Margin added to the search radius.
        /// @param[in] pair_batch_size Maximum element pairs per derivative batch.
        Contact(std::string instance_name1, std::string instance_name2, std::string surface_name1,
                std::string surface_name2, Tensor parameters, double mesh_size, int64_t pair_batch_size);
        /// Identifies the load for model archives and language bindings.
        /// @return Kind of this contact.
        LoadKind kind() const override { return LoadKind::contact; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<Contact>(*this); }
    };

    /// Applies contact within one surface using the initial-configuration exclusion rule.
    class ContactSelf final : public ContactBase
    {
      public:
        /// Selects the surface and the thresholds for initial normal exclusion.
        /// @param[in] instance_name Placed instance name.
        /// @param[in] surface_name Loaded surface name.
        /// @param[in] ignore_min_normal Lower limit of the normal exclusion transition.
        /// @param[in] ignore_max_normal Upper limit of the normal exclusion transition.
        /// @param[in] initial_detact_ratio Scale on the distance cutoff in the candidate search.
        /// @param[in] parameters Six contact penalty coefficients.
        /// @param[in] mesh_size Margin added to the search radius.
        /// @param[in] pair_batch_size Maximum element pairs per derivative batch.
        ContactSelf(std::string instance_name, std::string surface_name, double ignore_min_normal,
                    double ignore_max_normal, double initial_detact_ratio, Tensor parameters,
                    double mesh_size, int64_t pair_batch_size);
        /// Identifies the load for model archives and language bindings.
        /// @return Kind of this self-contact.
        LoadKind kind() const override { return LoadKind::contact_self; }
        /// Copies this load for an independent analysis.
        /// @return Load with the same targets and parameter tensors.
        std::shared_ptr<BaseLoad> clone() const override { return std::make_shared<ContactSelf>(*this); }
        /// Collects the contact fields and the initial normal exclusion parameters.
        /// @return Persistent self-contact attributes.
        Fields _serialize() const override;

      private:
        double _ignore_min_normal, _ignore_max_normal; ///< Initial normal exclusion thresholds.
        double _initial_detact_ratio; ///< Distance cutoff scale for the self-contact search.

        /// Filters candidate pairs whose normals point apart in the initial configuration.
        /// @param[in] y1 Current coordinates of the parent mesh.
        /// @param[in] y2 Second mesh coordinates, which are unused for self-contact.
        /// @param[in] max_search_length_ratio Default cross-contact search scale, superseded by the self-contact scale.
        /// @return Candidate pairs passing the initial normal exclusion rule.
        Tensor _filter_point_pairs(const Tensor &y1, const Tensor &y2,
                                   double max_search_length_ratio) const override;
    };
} // namespace torchfea
