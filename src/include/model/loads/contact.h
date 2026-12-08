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
        /// @param[in] p_assembly Analysis providing the placed shapes and coordinate layout.
        void initialize(const Assembly &p_assembly) override;
        /// Collects the contact parameters and persistent selection fields.
        /// @return Named attributes used to restore the interaction.
        Fields _serialize() const override;

      protected:
        std::string m_surface_name1, m_surface_name2; ///< Named contact regions.
        std::string m_instance_name1, m_instance_name2; ///< Placements owning the contact regions.
        bool m_is_self_contact = false; ///< Whether to search pairs within one surface.
        std::optional<BaseSurface> m_surface_element1, m_surface_element2; ///< Initialized surface integration data.
        Tensor m_initial1, m_initial2; ///< Reference coordinates of the parent meshes.

        /// Stores the penalty coefficients and the contact search and integration limits.
        /// @param[in] p_parameters Six penalty coefficients in their prescribed order.
        /// @param[in] p_mesh_size Extra margin in the midpoint search radius.
        /// @param[in] p_pair_batch_size Maximum element pairs per derivative batch.
        ContactBase(Tensor p_parameters, double p_mesh_size, int64_t p_pair_batch_size);
        /// Finds Gaussian-centroid pairs within the configured search radius.
        /// @param[in] p_y1 Current first surface's parent coordinates.
        /// @param[in] p_y2 Current second surface's parent coordinates.
        /// @param[in] p_max_search_length_ratio Scale on the distance cutoff.
        /// @return Candidate element pairs of shape [2, pair_count].
        virtual Tensor _filter_point_pairs(const Tensor &p_y1, const Tensor &p_y2,
                                           double p_max_search_length_ratio = 1.5) const;
        /// Computes the bounded number of element pairs for value-only integration.
        /// @return Maximum pair count per value batch.
        int64_t _value_batch_size() const;

      private:
        double m_mesh_size; ///< Margin added to the midpoint search radius.
        int64_t m_pair_batch_size; ///< Configured maximum pairs per differentiation batch.
        int64_t m_RGC_index1 = -1, m_RGC_index2 = -1; ///< Redundant blocks of the parent meshes.
        int64_t m_start1 = 0, m_start2 = 0; ///< Flattened RGC offsets of the parent meshes.

        struct _SurfaceValues
        {
            Tensor m_position; ///< Cartesian positions in quadrature and element order.
            Tensor m_normal; ///< Unit normals in the same order.
        };

        struct _PairValues
        {
            Tensor m_delta, m_normal1, m_normal2;
            Tensor m_distance, m_angle_step, m_distance_step;
            Tensor m_f, m_g, m_h, m_weight;
        };

        /// Returns the undeformed area weights at the surface quadrature points.
        /// @return First and second surface weights in quadrature and element order.
        std::array<Tensor, 2> _reference_weights() const;
        /// Computes the bounded number of element pairs for differentiation.
        /// @return Maximum pair count per derivative batch.
        int64_t _batch_size() const;
        /// Selects the deformed parent geometries and candidate element pairs.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Deformed first and second geometries and candidate pairs.
        std::tuple<Tensor, Tensor, Tensor> _configuration(at::TensorList p_RGC) const;
        /// Keeps the element pairs whose integrated penalty exceeds the activation cutoff.
        /// @param[in] p_y1 Deformed first parent coordinates.
        /// @param[in] p_y2 Deformed second parent coordinates.
        /// @param[in] p_pairs Candidate element pairs.
        /// @param[in] p_weights Reference quadrature weights of both surfaces.
        /// @return Active pairs in the same element index order.
        Tensor _active_pairs(const Tensor &p_y1, const Tensor &p_y2, const Tensor &p_pairs,
                             const std::array<Tensor, 2> &p_weights) const;

        /// Evaluates positions and unit normals at the requested quadrature points.
        /// @param[in] p_surface Surface integration data.
        /// @param[in] p_nodes Current parent coordinates.
        /// @param[in] p_elements Optional subset of the integration faces.
        /// @return Quadrature positions and unit normals.
        static _SurfaceValues _surface_values(const BaseSurface &p_surface, const Tensor &p_nodes,
                                              const Tensor &p_elements = {});
        /// Computes the Jacobian of positions and normals and the Hessian of unit normals.
        /// @param[in] p_surface Surface integration data.
        /// @param[in] p_nodes Current parent coordinates.
        /// @param[in] p_elements Faces indexed for this derivative batch.
        /// @param[in] p_second Whether to compute the Hessian.
        /// @return Jacobian of positions and normals, and optional Hessian of normals.
        static std::pair<Tensor, Tensor> _surface_derivatives(const BaseSurface &p_surface, const Tensor &p_nodes,
                                                              const Tensor &p_elements, bool p_second);
        /// Evaluates the contact penalty factors for the supplied element pairs.
        /// @param[in] p_first First surface's quadrature positions and unit normals.
        /// @param[in] p_second Second surface's quadrature positions and unit normals.
        /// @param[in] p_pairs Indices in the full surface element tables.
        /// @param[in] p_parameters Six contact penalty coefficients.
        /// @param[in] p_weights Reference quadrature weights of both surfaces.
        /// @param[in] p_value_pairs Optional indices into the subset of geometry.
        /// @return Penalty factors and reference integration weights.
        static _PairValues _pair_values(const _SurfaceValues &p_first, const _SurfaceValues &p_second, const Tensor &p_pairs,
                                        const Tensor &p_parameters, const std::array<Tensor, 2> &p_weights,
                                        const Tensor &p_value_pairs = {});
        /// Differentiates the penalty through the positions and unit normals.
        /// @param[in] p_value Penalty factors at the candidate quadrature pairs.
        /// @param[in] p_parameters Six contact penalty coefficients.
        /// @param[in] p_second Whether to compute the Hessian.
        /// @return Penalty gradient and optional Hessian with respect to the pair geometry.
        static std::pair<Tensor, Tensor> _pair_derivatives(const _PairValues &p_value, const Tensor &p_parameters,
                                                           bool p_second);

        /// Computes nodal forces and tangent blocks for one batch of active element pairs.
        /// @param[in] p_surfaces Contact surface connectivity and interpolation.
        /// @param[in] p_y1 Deformed first parent coordinates.
        /// @param[in] p_y2 Deformed second parent coordinates.
        /// @param[in] p_pairs Active element pairs.
        /// @param[in] p_parameters Six contact penalty coefficients.
        /// @param[in] p_weights Reference quadrature weights of both surfaces.
        /// @param[in] p_second_order Whether to compute the tangent blocks.
        /// @return Endpoint forces followed by the optional tangent blocks.
        static std::vector<Tensor> _batch_values(const std::array<BaseSurface, 2> &p_surfaces,
                                                  const Tensor &p_y1, const Tensor &p_y2, const Tensor &p_pairs,
                                                  const Tensor &p_parameters, const std::array<Tensor, 2> &p_weights,
                                                  bool p_second_order);
        /// Computes the penalty work of one batch using precomputed surface geometry.
        /// @param[in] p_first First surface's quadrature positions and unit normals.
        /// @param[in] p_second Second surface's quadrature positions and unit normals.
        /// @param[in] p_pairs Candidate element pairs.
        /// @param[in] p_parameters Six contact penalty coefficients.
        /// @param[in] p_weights Reference quadrature weights of both surfaces.
        /// @return Integrated penalty work.
        static Tensor _energy_values(const _SurfaceValues &p_first, const _SurfaceValues &p_second,
                                     const Tensor &p_pairs, const Tensor &p_parameters,
                                     const std::array<Tensor, 2> &p_weights);

        /// Computes the work of all candidate contact pairs.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @return Negative integrated penalty energy.
        Tensor _get_potential_energy(at::TensorList p_RGC) const override;
        /// Assembles the active contact forces and optional tangent in COO order.
        /// @param[in] p_RGC Redundant coordinate fields in assembly order.
        /// @param[in] p_if_onlyforce Omits the tangent when true.
        /// @return Force indices and values followed by optional tangent indices and values.
        std::vector<Tensor> _get_stiffness(at::TensorList p_RGC, bool p_if_onlyforce) const override;
    };

    /// Applies contact between two named surfaces.
    class Contact final : public ContactBase
    {
      public:
        /// Selects both placements and surfaces for cross contact.
        /// @param[in] p_instance_name1 First placement name.
        /// @param[in] p_instance_name2 Second placement name.
        /// @param[in] p_surface_name1 First surface name.
        /// @param[in] p_surface_name2 Second surface name.
        /// @param[in] p_parameters Six contact penalty coefficients.
        /// @param[in] p_mesh_size Margin added to the search radius.
        /// @param[in] p_pair_batch_size Maximum element pairs per derivative batch.
        Contact(std::string p_instance_name1, std::string p_instance_name2, std::string p_surface_name1,
                std::string p_surface_name2, Tensor p_parameters, double p_mesh_size, int64_t p_pair_batch_size);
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
        /// @param[in] p_instance_name Placed instance name.
        /// @param[in] p_surface_name Loaded surface name.
        /// @param[in] p_ignore_min_normal Lower limit of the normal exclusion transition.
        /// @param[in] p_ignore_max_normal Upper limit of the normal exclusion transition.
        /// @param[in] p_initial_detact_ratio Scale on the distance cutoff in the candidate search.
        /// @param[in] p_parameters Six contact penalty coefficients.
        /// @param[in] p_mesh_size Margin added to the search radius.
        /// @param[in] p_pair_batch_size Maximum element pairs per derivative batch.
        ContactSelf(std::string p_instance_name, std::string p_surface_name, double p_ignore_min_normal,
                    double p_ignore_max_normal, double p_initial_detact_ratio, Tensor p_parameters,
                    double p_mesh_size, int64_t p_pair_batch_size);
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
        double m_ignore_min_normal, m_ignore_max_normal; ///< Initial normal exclusion thresholds.
        double m_initial_detact_ratio; ///< Distance cutoff scale for the self-contact search.

        /// Filters candidate pairs whose normals point apart in the initial configuration.
        /// @param[in] p_y1 Current coordinates of the parent mesh.
        /// @param[in] p_y2 Second mesh coordinates, which are unused for self-contact.
        /// @param[in] p_max_search_length_ratio Default cross-contact search scale, superseded by the self-contact scale.
        /// @return Candidate pairs passing the initial normal exclusion rule.
        Tensor _filter_point_pairs(const Tensor &p_y1, const Tensor &p_y2,
                                   double p_max_search_length_ratio) const override;
    };
} // namespace torchfea
