#pragma once

#include "part.hpp"

#include <tuple>

namespace torchfea::api
{
    /// Material borrowed from a live element block.
    class MaterialsBase : public detail::View<const torchfea_handle_materials_base>
    {
    public:
        using View::View;

        /// Borrows a read-only material from a WeightedMaterial view.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] MaterialsBase get_material() const
        {
            return MaterialsBase(detail::output<const torchfea_handle_materials_base *>(
                torchfea_function_WeightedMaterial_get_material, this->get()));
        }

        /// Integrate physical density over the selected material region.
        /// @param[in] p_density Physical density in full block order.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_volume_fraction(const Tensor &p_density) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_WeightedMaterial_get_volume_fraction, this->get(), p_density.get()));
        }

        /// Read material ratio from WeightedMaterial.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_parameters() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_WeightedMaterial_get_parameters,
                                                                   this->get()));
        }

        /// Read the prepared material ratio from WeightedMaterial.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_material_ratio() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_WeightedMaterial_get_material_ratio, this->get()));
        }

        /// Evaluates stored energy per unit reference volume for a single material.
        /// @param[in] p_F Deformation gradients [material row,q,3,3].
        /// @return Strain energy density c3 tensor.
        [[nodiscard]] Tensor strain_energy_density_c3(const Tensor &p_F) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_MaterialsBase_strain_energy_density_C3, this->get(), p_F.get()));
        }

        /// Evaluates first Piola stress and the optional consistent material tangent.
        /// @param[in] p_F Deformation gradients [material row,q,3,3].
        /// @param[in] p_tangent Nonzero to evaluate the tangent.
        /// @return stress, tangent, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> material_constitutive_c3(const Tensor &p_F, bool p_tangent) const
        {
            torchfea_handle_tensor *stress{};
            torchfea_handle_tensor *tangent{};
            detail::check(torchfea_function_MaterialsBase_material_Constitutive_C3(this->get(), p_F.get(), p_tangent,
                                                                                   &stress, &tangent));
            return {Tensor(stress), Tensor(tangent)};
        }

        /// Copies all LinearElastic parameters into independent tensor handles.
        /// @return young, poisson, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_linear_elastic_parameters() const
        {
            torchfea_handle_tensor *young{};
            torchfea_handle_tensor *poisson{};
            detail::check(torchfea_function_LinearElastic_get_parameters(this->get(), &young, &poisson));
            return {Tensor(young), Tensor(poisson)};
        }

        /// Copies all NeoHookean parameters into independent tensor handles.
        /// @return mu, kappa, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_neo_hookean_parameters() const
        {
            torchfea_handle_tensor *mu{};
            torchfea_handle_tensor *kappa{};
            detail::check(torchfea_function_NeoHookean_get_parameters(this->get(), &mu, &kappa));
            return {Tensor(mu), Tensor(kappa)};
        }

        /// Copies all NeoHookeanLnJ parameters into independent tensor handles.
        /// @return mu, kappa, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_neo_hookean_lnj_parameters() const
        {
            torchfea_handle_tensor *mu{};
            torchfea_handle_tensor *kappa{};
            detail::check(torchfea_function_NeoHookeanLnJ_get_parameters(this->get(), &mu, &kappa));
            return {Tensor(mu), Tensor(kappa)};
        }

        /// Copies all MooneyRivlin parameters into independent tensor handles.
        /// @return c10, c01, kappa, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor> get_mooney_rivlin_parameters() const
        {
            torchfea_handle_tensor *c10{};
            torchfea_handle_tensor *c01{};
            torchfea_handle_tensor *kappa{};
            detail::check(torchfea_function_MooneyRivlin_get_parameters(this->get(), &c10, &c01, &kappa));
            return {Tensor(c10), Tensor(c01), Tensor(kappa)};
        }

        /// Copies all Yeoh parameters into independent tensor handles.
        /// @return c1, c2, c3, kappa, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor, Tensor> get_yeoh_parameters() const
        {
            torchfea_handle_tensor *c1{};
            torchfea_handle_tensor *c2{};
            torchfea_handle_tensor *c3{};
            torchfea_handle_tensor *kappa{};
            detail::check(torchfea_function_Yeoh_get_parameters(this->get(), &c1, &c2, &c3, &kappa));
            return {Tensor(c1), Tensor(c2), Tensor(c3), Tensor(kappa)};
        }

        /// Copies all Gent parameters into independent tensor handles.
        /// @return mu, jm, kappa, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor> get_gent_parameters() const
        {
            torchfea_handle_tensor *mu{};
            torchfea_handle_tensor *jm{};
            torchfea_handle_tensor *kappa{};
            detail::check(torchfea_function_Gent_get_parameters(this->get(), &mu, &jm, &kappa));
            return {Tensor(mu), Tensor(jm), Tensor(kappa)};
        }

        /// Copies all ArrudaBoyce parameters into independent tensor handles.
        /// @return mu, n, kappa, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor> get_arruda_boyce_parameters() const
        {
            torchfea_handle_tensor *mu{};
            torchfea_handle_tensor *n{};
            torchfea_handle_tensor *kappa{};
            detail::check(torchfea_function_ArrudaBoyce_get_parameters(this->get(), &mu, &n, &kappa));
            return {Tensor(mu), Tensor(n), Tensor(kappa)};
        }

        /// Copies all Ogden parameters into independent tensor handles.
        /// @return mu, alpha, kappa, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor> get_ogden_parameters() const
        {
            torchfea_handle_tensor *mu{};
            torchfea_handle_tensor *alpha{};
            torchfea_handle_tensor *kappa{};
            detail::check(torchfea_function_Ogden_get_parameters(this->get(), &mu, &alpha, &kappa));
            return {Tensor(mu), Tensor(alpha), Tensor(kappa)};
        }

        /// Copies the prepared young parameter.
        /// @return Linear elastic young tensor.
        [[nodiscard]] Tensor get_linear_elastic_young() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_LinearElastic_get_young, this->get()));
        }

        /// Copies the prepared poisson parameter.
        /// @return Linear elastic poisson tensor.
        [[nodiscard]] Tensor get_linear_elastic_poisson() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_LinearElastic_get_poisson, this->get()));
        }

        /// Copies the prepared mu parameter.
        /// @return Neo hookean mu tensor.
        [[nodiscard]] Tensor get_neo_hookean_mu() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookean_get_mu, this->get()));
        }

        /// Copies the prepared kappa parameter.
        /// @return Neo hookean kappa tensor.
        [[nodiscard]] Tensor get_neo_hookean_kappa() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookean_get_kappa, this->get()));
        }

        /// Copies the prepared mu parameter.
        /// @return Neo hookean lnj mu tensor.
        [[nodiscard]] Tensor get_neo_hookean_lnj_mu() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookeanLnJ_get_mu, this->get()));
        }

        /// Copies the prepared kappa parameter.
        /// @return Neo hookean lnj kappa tensor.
        [[nodiscard]] Tensor get_neo_hookean_lnj_kappa() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_NeoHookeanLnJ_get_kappa, this->get()));
        }

        /// Copies the prepared c10 parameter.
        /// @return Mooney rivlin c10 tensor.
        [[nodiscard]] Tensor get_mooney_rivlin_c10() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_MooneyRivlin_get_c10, this->get()));
        }

        /// Copies the prepared c01 parameter.
        /// @return Mooney rivlin c01 tensor.
        [[nodiscard]] Tensor get_mooney_rivlin_c01() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_MooneyRivlin_get_c01, this->get()));
        }

        /// Copies the prepared kappa parameter.
        /// @return Mooney rivlin kappa tensor.
        [[nodiscard]] Tensor get_mooney_rivlin_kappa() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_MooneyRivlin_get_kappa, this->get()));
        }

        /// Copies the prepared c1 parameter.
        /// @return Yeoh c1 tensor.
        [[nodiscard]] Tensor get_yeoh_c1() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Yeoh_get_c1, this->get()));
        }

        /// Copies the prepared c2 parameter.
        /// @return Yeoh c2 tensor.
        [[nodiscard]] Tensor get_yeoh_c2() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Yeoh_get_c2, this->get()));
        }

        /// Copies the prepared c3 parameter.
        /// @return Yeoh c3 tensor.
        [[nodiscard]] Tensor get_yeoh_c3() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Yeoh_get_c3, this->get()));
        }

        /// Copies the prepared kappa parameter.
        /// @return Yeoh kappa tensor.
        [[nodiscard]] Tensor get_yeoh_kappa() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Yeoh_get_kappa, this->get()));
        }

        /// Copies the prepared mu parameter.
        /// @return Gent mu tensor.
        [[nodiscard]] Tensor get_gent_mu() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Gent_get_mu, this->get()));
        }

        /// Copies the prepared Jm parameter.
        /// @return Gent jm tensor.
        [[nodiscard]] Tensor get_gent_jm() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Gent_get_jm, this->get()));
        }

        /// Copies the prepared kappa parameter.
        /// @return Gent kappa tensor.
        [[nodiscard]] Tensor get_gent_kappa() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Gent_get_kappa, this->get()));
        }

        /// Copies the prepared mu parameter.
        /// @return Arruda boyce mu tensor.
        [[nodiscard]] Tensor get_arruda_boyce_mu() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_ArrudaBoyce_get_mu, this->get()));
        }

        /// Copies the prepared N parameter.
        /// @return Arruda boyce n tensor.
        [[nodiscard]] Tensor get_arruda_boyce_n() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_ArrudaBoyce_get_n, this->get()));
        }

        /// Copies the prepared kappa parameter.
        /// @return Arruda boyce kappa tensor.
        [[nodiscard]] Tensor get_arruda_boyce_kappa() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_ArrudaBoyce_get_kappa, this->get()));
        }

        /// Copies the prepared mu parameter.
        /// @return Ogden mu tensor.
        [[nodiscard]] Tensor get_ogden_mu() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Ogden_get_mu, this->get()));
        }

        /// Copies the prepared alpha parameter.
        /// @return Ogden alpha tensor.
        [[nodiscard]] Tensor get_ogden_alpha() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Ogden_get_alpha, this->get()));
        }

        /// Copies the prepared kappa parameter.
        /// @return Ogden kappa tensor.
        [[nodiscard]] Tensor get_ogden_kappa() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Ogden_get_kappa, this->get()));
        }
    };

    /// Energy contribution borrowed from an element block.
    class ElementEnergy : public detail::View<const torchfea_handle_element_energy>
    {
    public:
        using View::View;

        /// Evaluate a single integrated energy contribution.
        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_potential_energy(const Tensor &p_u) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_ElementEnergy_get_potential_energy,
                                                                   this->get(), p_u.get()));
        }

        /// Evaluate local force and optional stiffness before assembly.
        /// @param[in] p_u Block-local displacements [element,node,3].
        /// @param[in] p_tangent Nonzero to compute the tangent.
        /// @return force, tangent, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_force_and_tangent(const Tensor &p_u, bool p_tangent) const
        {
            torchfea_handle_tensor *force{};
            torchfea_handle_tensor *tangent{};
            detail::check(torchfea_function_ElementEnergy_get_force_and_tangent(this->get(), p_u.get(), p_tangent,
                                                                                &force, &tangent));
            return {Tensor(force), Tensor(tangent)};
        }

        /// Read penalty factor from FSkewPenalty.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_parameters() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_FSkewPenalty_get_parameters, this->get()));
        }

        /// Read the prepared penalty factor from FSkewPenalty.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_penalty_factor() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_FSkewPenalty_get_penalty_factor,
                                                                   this->get()));
        }
    };

    /// Read-only solid block in an initialized assembly.
    class Element3D : public detail::View<const torchfea_handle_element_3d>
    {
    public:
        using View::View;

        /// Borrows a read-only energy from an Element3D view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] ElementEnergy get_energy(const std::string &p_name) const
        {
            return ElementEnergy(detail::output<const torchfea_handle_element_energy *>(
                torchfea_function_Element3D_get_energy, this->get(), p_name.c_str()));
        }

        /// Counts local faces of a solid element.
        /// @return Number of local faces.
        [[nodiscard]] std::size_t get_surface_count() const
        {
            return detail::output<std::size_t>(torchfea_function_Element3D_get_surface_count, this->get());
        }

        /// Copies the ordered local node indices for one face.
        /// @param[in] p_index Zero-based local face number.
        /// @return Owned int64 CPU vector in face winding order.
        [[nodiscard]] Tensor get_surface_nodes(std::size_t p_index) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_surface_nodes,
                                                                   this->get(), p_index));
        }

        /// Part-local RGC indices [element,node,3] in connectivity order.
        /// @return Local rgc indices tensor.
        [[nodiscard]] Tensor get_local_rgc_indices() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_local_rgc_indices,
                                                                   this->get()));
        }

        /// Current reference integration points [element,q,3] in reference coordinates.
        /// @return Gaussian points tensor.
        [[nodiscard]] Tensor get_gaussian_points() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_gaussian_points, this->get()));
        }

        /// Retains the active solid topology after order elevation.
        /// @return An owned ElementDefinition handle.
        [[nodiscard]] ElementDefinition get_definition() const
        {
            return ElementDefinition(detail::output<torchfea_handle_element_definition *>(
                torchfea_function_Element3D_get_definition, this->get()));
        }

        /// Integrates volume shape functions and combines contributions at shared nodes.
        /// @return nodes, volumes, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_nodal_volumes() const
        {
            torchfea_handle_tensor *nodes{};
            torchfea_handle_tensor *volumes{};
            detail::check(torchfea_function_Element3D_get_nodal_volumes(this->get(), &nodes, &volumes));
            return {Tensor(nodes), Tensor(volumes)};
        }

        /// Evaluates first Piola stress across all material regions of a solid block.
        /// @param[in] p_F Part-local deformation gradients [element,q,3,3].
        /// @return First piola stress from gradient tensor.
        [[nodiscard]] Tensor get_first_piola_stress_from_gradient(const Tensor &p_F) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_Element3D_get_first_piola_stress_from_gradient, this->get(), p_F.get()));
        }

        /// Borrows a read-only material from an Element3D view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] MaterialsBase get_material(const std::string &p_name) const
        {
            return MaterialsBase(detail::output<const torchfea_handle_materials_base *>(
                torchfea_function_Element3D_get_material, this->get(), p_name.c_str()));
        }

        /// Evaluates potential energy in part-local coordinates.
        /// @param[in] p_displacement Part-local float64 displacements [3*nodes] or [nodes,3].
        /// @return Potential energy tensor.
        [[nodiscard]] Tensor get_potential_energy(const Tensor &p_displacement) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_potential_energy,
                                                                   this->get(), p_displacement.get()));
        }

        /// Evaluates force contributions in part-local coordinates.
        /// @param[in] p_displacement Part-local float64 displacements [3*nodes] or [nodes,3].
        /// @return force indices, force values, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_force(const Tensor &p_displacement) const
        {
            torchfea_handle_tensor *force_indices{};
            torchfea_handle_tensor *force_values{};
            detail::check(torchfea_function_Element3D_get_force(this->get(), p_displacement.get(), &force_indices,
                                                                &force_values));
            return {Tensor(force_indices), Tensor(force_values)};
        }

        /// Evaluates force and tangent contributions in part-local coordinates.
        /// @param[in] p_displacement Part-local float64 displacements [3*nodes] or [nodes,3].
        /// @return force indices, force values, indices, values, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor, Tensor> get_force_and_tangent(
            const Tensor &p_displacement) const
        {
            torchfea_handle_tensor *force_indices{};
            torchfea_handle_tensor *force_values{};
            torchfea_handle_tensor *indices{};
            torchfea_handle_tensor *values{};
            detail::check(torchfea_function_Element3D_get_force_and_tangent(
                this->get(), p_displacement.get(), &force_indices, &force_values, &indices, &values));
            return {Tensor(force_indices), Tensor(force_values), Tensor(indices), Tensor(values)};
        }

        /// Reads prepared jacobian.
        /// @return Jacobian tensor.
        [[nodiscard]] Tensor get_jacobian() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_jacobian, this->get()));
        }

        /// Reads prepared gradients.
        /// @return Gradients tensor.
        [[nodiscard]] Tensor get_gradients() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_gradients, this->get()));
        }

        /// Reads prepared weights.
        /// @return Weights tensor.
        [[nodiscard]] Tensor get_weights() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_weights, this->get()));
        }

        /// Interpolation values [q,node].
        /// @return Shape functions tensor.
        [[nodiscard]] Tensor get_shape_functions() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_shape_functions, this->get()));
        }

        /// Physical second derivatives of the shape functions [element,q,node,3,3].
        /// @return Shape hessians tensor.
        [[nodiscard]] Tensor get_shape_hessians() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_shape_hessians, this->get()));
        }

        /// Deformation gradients [element,q,3,3].
        /// @param[in] p_displacement Part-local float64 displacements [node,3] or [3*node].
        /// @return Deformation gradient tensor.
        [[nodiscard]] Tensor get_deformation_gradient(const Tensor &p_displacement) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_deformation_gradient,
                                                                   this->get(), p_displacement.get()));
        }

        /// Energy per reference volume [element,q].
        /// @param[in] p_displacement Part-local float64 displacements [node,3] or [3*node].
        /// @return Strain energy density tensor.
        [[nodiscard]] Tensor get_strain_energy_density(const Tensor &p_displacement) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_Element3D_get_strain_energy_density, this->get(), p_displacement.get()));
        }

        /// First Piola stress [element,q,3,3].
        /// @param[in] p_displacement Part-local float64 displacements [node,3] or [3*node].
        /// @return First piola stress tensor.
        [[nodiscard]] Tensor get_first_piola_stress(const Tensor &p_displacement) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Element3D_get_first_piola_stress,
                                                                   this->get(), p_displacement.get()));
        }

        /// Reads prepared num nodes per element.
        /// @return Num nodes per element.
        [[nodiscard]] std::int64_t get_num_nodes_per_element() const
        {
            return detail::output<std::int64_t>(torchfea_function_Element3D_get_num_nodes_per_element, this->get());
        }

        /// Reads prepared num elements.
        /// @return Num elements.
        [[nodiscard]] std::int64_t get_num_elements() const
        {
            return detail::output<std::int64_t>(torchfea_function_Element3D_get_num_elements, this->get());
        }
    };

    /// Read-only surface of a built part.
    class Surface : public detail::View<const torchfea_handle_surface>
    {
    public:
        using View::View;

        /// Copies the initialized face selections, including the generated part exterior.
        /// @return An owned SurfaceDefinition handle.
        [[nodiscard]] SurfaceDefinition get_definition() const
        {
            return SurfaceDefinition(detail::output<torchfea_handle_surface_definition *>(
                torchfea_function_Surface_get_definition, this->get()));
        }

        /// Triangulates the named surface before geometry preparation.
        /// @return Owned int64 CPU tensor [triangle,3] of part-local nodes.
        [[nodiscard]] Tensor get_triangle_mesh() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Surface_get_triangle_mesh, this->get()));
        }

        /// Counts interpolation families on the device.
        /// @return Number of entries.
        [[nodiscard]] std::size_t get_group_count() const
        {
            return detail::output<std::size_t>(torchfea_function_Surface_get_group_count, this->get());
        }

        /// Copies the connectivity of one interpolation family.
        /// @param[in] p_index Zero-based entry index.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_connectivity(std::size_t p_index) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Surface_get_connectivity,
                                                                   this->get(), p_index));
        }

        /// Copies the normals of one interpolation family.
        /// @param[in] p_index Zero-based entry index.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_normals(std::size_t p_index) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Surface_get_normals, this->get(), p_index));
        }

        /// Copies the points of one interpolation family.
        /// @param[in] p_index Zero-based entry index.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_points(std::size_t p_index) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Surface_get_points, this->get(), p_index));
        }

        /// Copies the weights of one interpolation family.
        /// @param[in] p_index Zero-based entry index.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_weights(std::size_t p_index) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Surface_get_weights, this->get(), p_index));
        }

        /// Copies the jacobian of one interpolation family.
        /// @param[in] p_index Zero-based entry index.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_jacobian(std::size_t p_index) const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Surface_get_jacobian, this->get(), p_index));
        }

        /// Copies the det jacobian of one interpolation family.
        /// @param[in] p_index Zero-based entry index.
        /// @return Owned tensor on success.
        [[nodiscard]] Tensor get_det_jacobian(std::size_t p_index) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Surface_get_det_jacobian,
                                                                   this->get(), p_index));
        }
    };

    /// Read-only part in a built assembly.
    class Part : public detail::View<const torchfea_handle_part>
    {
    public:
        using View::View;

        /// Borrows a read-only surface from a Part view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] Surface get_surface(const std::string &p_name) const
        {
            return Surface(detail::output<const torchfea_handle_surface *>(torchfea_function_Part_get_surface,
                                                                           this->get(), p_name.c_str()));
        }

        /// Copies the original coordinates before any order promotion.
        /// @return Nodes tensor.
        [[nodiscard]] Tensor get_nodes() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Part_get_nodes, this->get()));
        }

        /// Copies the reference coordinates including promoted midside nodes.
        /// @return Reference nodes tensor.
        [[nodiscard]] Tensor get_reference_nodes() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Part_get_reference_nodes, this->get()));
        }

        /// Counts reference nodes including any generated midside nodes.
        /// @return Node count.
        [[nodiscard]] std::int64_t get_node_count() const
        {
            return detail::output<std::int64_t>(torchfea_function_Part_get_node_count, this->get());
        }

        /// Counts node sets on the resolved mesh.
        /// @return Node set count.
        [[nodiscard]] std::size_t get_node_set_count() const
        {
            return detail::output<std::size_t>(torchfea_function_Part_get_node_set_count, this->get());
        }

        /// Reads a node set name by zero-based index.
        /// @param[in] p_index Position in sorted name order.
        /// @return An independent copy of the text.
        [[nodiscard]] std::string get_node_set_name(std::size_t p_index) const
        {
            return detail::text(
                detail::output<const char *>(torchfea_function_Part_get_node_set_name, this->get(), p_index));
        }

        /// Copies a resolved node set including any promoted midside nodes.
        /// @param[in] p_name Registered node set name.
        /// @return Node set tensor.
        [[nodiscard]] Tensor get_node_set(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Part_get_node_set, this->get(),
                                                                   p_name.c_str()));
        }

        /// Copies mixed-width face connectivity in the original surface selection order.
        /// @param[in] p_name Registered or generated surface name.
        /// @return offsets, nodes, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_surface_connectivity(const std::string &p_name) const
        {
            torchfea_handle_tensor *offsets{};
            torchfea_handle_tensor *nodes{};
            detail::check(
                torchfea_function_Part_get_surface_connectivity(this->get(), p_name.c_str(), &offsets, &nodes));
            return {Tensor(offsets), Tensor(nodes)};
        }

        /// Borrows a read-only element from a Part view.
        /// @param[in] p_name Nonempty UTF-8 name.
        /// @return Borrowed view. The parent must remain alive and unchanged.
        [[nodiscard]] Element3D get_element(const std::string &p_name) const
        {
            return Element3D(detail::output<const torchfea_handle_element_3d *>(torchfea_function_Part_get_element,
                                                                                this->get(), p_name.c_str()));
        }
    };

    /// Part placed in an initialized assembly.
    class Instance : public detail::View<const torchfea_handle_instance>
    {
    public:
        using View::View;

        /// Assembly RGC indices [element,node,3] for this instance.
        /// @param[in] p_name Element block name in the source part.
        /// @return Element rgc indices tensor.
        [[nodiscard]] Tensor get_element_rgc_indices(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_element_rgc_indices,
                                                                   this->get(), p_name.c_str()));
        }

        /// Direct GC indices [element,node,3], with -1 for eliminated coordinates.
        /// @param[in] p_name Element block name in the source part.
        /// @return Element gc indices tensor.
        [[nodiscard]] Tensor get_element_gc_indices(const std::string &p_name) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_element_gc_indices,
                                                                   this->get(), p_name.c_str()));
        }

        /// Returns placed coordinates [node,3] including midside nodes.
        /// @return Nodes tensor.
        [[nodiscard]] Tensor get_nodes() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_nodes, this->get()));
        }

        /// Copies the initialized translation vector [3]. An unset vector is zero.
        /// @return Translation tensor.
        [[nodiscard]] Tensor get_translation() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_translation, this->get()));
        }

        /// Copies the initialized rotation vector [3]. An unset vector is zero.
        /// @return Rotation tensor.
        [[nodiscard]] Tensor get_rotation() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_rotation, this->get()));
        }

        /// Returns selected placed nodes, preserving the order and repetitions of the input rows.
        /// @param[in] p_indices Flat int64 part-local node indices, including any promoted nodes.
        /// @return Selected nodes tensor.
        [[nodiscard]] Tensor get_selected_nodes(const Tensor &p_indices) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_selected_nodes,
                                                                   this->get(), p_indices.get()));
        }

        /// Expands part-local node indices into assembly RGC indices in XYZ order.
        /// @param[in] p_indices Flat int64 part-local node indices, including any promoted nodes.
        /// @return Node rgc indices tensor.
        [[nodiscard]] Tensor get_node_rgc_indices(const Tensor &p_indices) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_node_rgc_indices,
                                                                   this->get(), p_indices.get()));
        }

        /// Rotates this instance's displacement block into its source part frame.
        /// @param[in] p_rgc Full flat float64 displacement vector for the entire assembly.
        /// @return Local displacement tensor.
        [[nodiscard]] Tensor get_local_displacement(const Tensor &p_rgc) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_local_displacement,
                                                                   this->get(), p_rgc.get()));
        }

        /// Returns placement rotation [3,3].
        /// @return Rotation matrix tensor.
        [[nodiscard]] Tensor get_rotation_matrix() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_rotation_matrix, this->get()));
        }

        /// Evaluates potential energy in full assembly coordinates.
        /// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
        /// @return Potential energy tensor.
        [[nodiscard]] Tensor get_potential_energy(const Tensor &p_rgc) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_Instance_get_potential_energy,
                                                                   this->get(), p_rgc.get()));
        }

        /// Evaluates force contributions in full assembly coordinates.
        /// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
        /// @return force indices, force values, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_force(const Tensor &p_rgc) const
        {
            torchfea_handle_tensor *force_indices{};
            torchfea_handle_tensor *force_values{};
            detail::check(
                torchfea_function_Instance_get_force(this->get(), p_rgc.get(), &force_indices, &force_values));
            return {Tensor(force_indices), Tensor(force_values)};
        }

        /// Evaluates force and tangent contributions in full assembly coordinates.
        /// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
        /// @return force indices, force values, indices, values, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor, Tensor> get_force_and_tangent(const Tensor &p_rgc) const
        {
            torchfea_handle_tensor *force_indices{};
            torchfea_handle_tensor *force_values{};
            torchfea_handle_tensor *indices{};
            torchfea_handle_tensor *values{};
            detail::check(torchfea_function_Instance_get_force_and_tangent(this->get(), p_rgc.get(), &force_indices,
                                                                           &force_values, &indices, &values));
            return {Tensor(force_indices), Tensor(force_values), Tensor(indices), Tensor(values)};
        }
    };

    /// Built reference point.
    class ReferencePoint : public detail::View<const torchfea_handle_reference_point>
    {
    public:
        using View::View;

        /// Copies the initialized position [3].
        /// @return Node tensor.
        [[nodiscard]] Tensor get_node() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_ReferencePoint_get_node, this->get()));
        }

        /// Locates the translation components of a reference point in the full displacement vector.
        /// @return Translation indices tensor.
        [[nodiscard]] Tensor get_translation_indices() const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(
                torchfea_function_ReferencePoint_get_translation_indices, this->get()));
        }
    };

    /// Load component borrowed from an assembly.
    class BaseLoad : public detail::View<const torchfea_handle_load>
    {
    public:
        using View::View;

        /// Reports whether this load is bound to an active work condition.
        /// @return True when the queried condition holds.
        [[nodiscard]] bool has_parameters() const
        {
            return detail::output<std::int32_t>(torchfea_function_BaseLoad_has_parameters, this->get()) != 0;
        }

        /// Returns active flattened load values with their graph.
        /// @return Parameter values tensor.
        [[nodiscard]] Tensor get_parameter_values() const
        {
            return Tensor(
                detail::output<torchfea_handle_tensor *>(torchfea_function_BaseLoad_get_parameter_values, this->get()));
        }

        /// Evaluates potential energy in full assembly coordinates.
        /// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
        /// @return Potential energy tensor.
        [[nodiscard]] Tensor get_potential_energy(const Tensor &p_rgc) const
        {
            return Tensor(detail::output<torchfea_handle_tensor *>(torchfea_function_BaseLoad_get_potential_energy,
                                                                   this->get(), p_rgc.get()));
        }

        /// Evaluates force contributions in full assembly coordinates.
        /// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
        /// @return force indices, force values, in that order.
        [[nodiscard]] std::pair<Tensor, Tensor> get_force(const Tensor &p_rgc) const
        {
            torchfea_handle_tensor *force_indices{};
            torchfea_handle_tensor *force_values{};
            detail::check(
                torchfea_function_BaseLoad_get_force(this->get(), p_rgc.get(), &force_indices, &force_values));
            return {Tensor(force_indices), Tensor(force_values)};
        }

        /// Evaluates force and tangent contributions in full assembly coordinates.
        /// @param[in] p_rgc Full assembly float64 displacements [num_rgc].
        /// @return force indices, force values, indices, values, in that order.
        [[nodiscard]] std::tuple<Tensor, Tensor, Tensor, Tensor> get_force_and_tangent(const Tensor &p_rgc) const
        {
            torchfea_handle_tensor *force_indices{};
            torchfea_handle_tensor *force_values{};
            torchfea_handle_tensor *indices{};
            torchfea_handle_tensor *values{};
            detail::check(torchfea_function_BaseLoad_get_force_and_tangent(this->get(), p_rgc.get(), &force_indices,
                                                                           &force_values, &indices, &values));
            return {Tensor(force_indices), Tensor(force_values), Tensor(indices), Tensor(values)};
        }
    };
}
