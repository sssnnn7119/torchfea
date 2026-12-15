#include "common.h"

#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"

using namespace torchfea::detail;

namespace
{
    /// @param[in] p_element Block under construction.
    /// @return Editable block owned by a single caller.
    torchfea::ElementDefinition &editable_block(torchfea_handle_element_definition *p_element)
    {
        auto &handle = required(p_element);
        require(handle.m_value.use_count() == 1, "Cannot mutate a shared block.");
        const auto block = handle.m_editable.lock();
        require(bool(block), "Cannot mutate a borrowed block definition.");
        return *block;
    }

    /// Creates one element block with optional material assignment.
    /// @param[in] p_connectivity Flattened row-major node indices.
    /// @param[in] p_size Number of indices across all rows.
    /// @param[in] p_material Optional material shared by the entire block.
    /// @return Owned block definition.
    template <class T>
    torchfea_handle_element_definition *element_definition(const int64_t *p_connectivity, const size_t p_size,
                                                           const torchfea_handle_material_definition *p_material)
    {
        constexpr size_t width = T::Model::m_num_nodes_per_elem;
        require(p_size <= std::vector<int64_t>().max_size() && p_size && p_size % width == 0 && p_connectivity,
                "Expected complete connectivity rows.");
        const auto material = p_material ? p_material->m_value : nullptr;
        std::vector<std::vector<int64_t>> rows;
        rows.reserve(p_size / width);
        for (size_t offset = 0; offset < p_size; offset += width)
        {
            rows.emplace_back(p_connectivity + offset, p_connectivity + offset + width);
        }
        auto block = std::make_shared<T>(std::move(rows), material);
        return new torchfea_handle_element_definition{block, block};
    }

    /// Borrows an element only after all components have been prepared successfully.
    /// @param[in] p_view Solid block in a live assembly.
    /// @return Prepared block for geometry queries and component evaluation.
    const torchfea::Element3D &prepared_solid(const torchfea_handle_element_3d *p_view)
    {
        const auto &block = borrow<const torchfea::Element3D>(p_view);
        const auto part = block.get_parent().lock();
        const auto owner = part->get_parent().lock();
        require(owner && owner->is_prepared(), "Call Assembly_prepare before numerical evaluation.");
        return block;
    }
} // namespace

extern "C"
{
torchfea_status torchfea_function_Element3DDefinition_add_energy(
    torchfea_handle_element_definition *p_element, const torchfea_handle_element_energy_definition *p_energy,
    const char *p_name)
{
    return invoke_api(
        [&]
        {
            auto &block = dynamic_cast<torchfea::Element3DDefinition &>(editable_block(p_element));
            block.add_energy(required(p_energy).m_value, name(p_name));
        });
}

torchfea_status torchfea_function_Element3DDefinition_delete_energy(torchfea_handle_element_definition *p_element,
                                                                    const char *p_name)
{
    return invoke_api(
        [&]
        {
            auto &block = dynamic_cast<torchfea::Element3DDefinition &>(editable_block(p_element));
            if (!block.delete_energy(name(p_name)))
            {
                throw std::out_of_range("Unknown element energy.");
            }
        });
}

torchfea_status torchfea_function_Element3DDefinition_get_energy_count(
    const torchfea_handle_element_definition *p_element, size_t *p_out_count)
{
    return output(p_out_count,
                  [&]
                  {
                      const auto &block = read_record<torchfea::Element3DDefinition>(p_element);
                      return block.get_energies().size();
                  });
}

torchfea_status torchfea_function_Element3DDefinition_get_energy_name(
    const torchfea_handle_element_definition *p_element, size_t p_index, const char **p_out_name)
{
    return output(p_out_name,
                  [&]
                  {
                      const auto &block = read_record<torchfea::Element3DDefinition>(p_element);
                      return entry_name(block.get_energies(), p_index);
                  });
}

torchfea_status torchfea_function_Element3DDefinition_get_energy(
    const torchfea_handle_element_definition *p_element, const char *p_name,
    torchfea_handle_element_energy_definition **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &block = read_record<torchfea::Element3DDefinition>(p_element);
                      return new torchfea_handle_element_energy_definition{block.get_energies().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_ElementEnergyDefinition_get_type(
    const torchfea_handle_element_energy_definition *p_definition, const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

void torchfea_destroy_ElementEnergyDefinition(torchfea_handle_element_energy_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_Element3D_get_energy(const torchfea_handle_element_3d *p_element, const char *p_name,
                                                       const torchfea_handle_element_energy **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Element3D>(p_element).get_energy(name(p_name)); });
}

torchfea_status torchfea_function_ElementEnergy_get_potential_energy(const torchfea_handle_element_energy *p_component,
                                                                     const torchfea_handle_tensor *p_u,
                                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::ElementEnergy>(p_component);
                      return owned(component.get_potential_energy(tensor(p_u)));
                  });
}

torchfea_status torchfea_function_ElementEnergy_get_force_and_tangent(const torchfea_handle_element_energy *p_component,
                                                                      const torchfea_handle_tensor *p_u,
                                                                      int32_t p_tangent,
                                                                      torchfea_handle_tensor **p_out_force,
                                                                      torchfea_handle_tensor **p_out_tangent)
{
    return output_tensors(
        std::array{p_out_force, p_out_tangent},
        [&]
        {
            const auto &component = borrow<const torchfea::ElementEnergy>(p_component);
            auto [force, tangent] = component.get_force_and_tangent(tensor(p_u), p_tangent != 0);
            return std::array{std::move(force), p_tangent ? std::move(tangent) : torch::Tensor{}};
        },
        !p_tangent);
}

torchfea_status torchfea_create_C3D4Definition(const int64_t *p_connectivity, const size_t p_size,
                                               const torchfea_handle_material_definition *p_material,
                                               torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D4Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D6Definition(const int64_t *p_connectivity, const size_t p_size,
                                               const torchfea_handle_material_definition *p_material,
                                               torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D6Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D8Definition(const int64_t *p_connectivity, const size_t p_size,
                                               const torchfea_handle_material_definition *p_material,
                                               torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D8Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D10Definition(const int64_t *p_connectivity, const size_t p_size,
                                                const torchfea_handle_material_definition *p_material,
                                                torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D10Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D15Definition(const int64_t *p_connectivity, const size_t p_size,
                                                const torchfea_handle_material_definition *p_material,
                                                torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D15Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_create_C3D20Definition(const int64_t *p_connectivity, const size_t p_size,
                                                const torchfea_handle_material_definition *p_material,
                                                torchfea_handle_element_definition **p_out_element)
{
    return output(p_out_element,
                  [&] { return element_definition<torchfea::C3D20Definition>(p_connectivity, p_size, p_material); });
}

torchfea_status torchfea_function_ElementDefinition_get_connectivity(
    const torchfea_handle_element_definition *p_element, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &rows = required(p_element).m_value->m_elems;
                      const auto width = rows.empty() ? 0 : rows.front().size();
                      auto result =
                          torch::empty({static_cast<int64_t>(rows.size()), static_cast<int64_t>(width)}, torch::kLong);
                      auto *values = result.data_ptr<int64_t>();
                      for (const auto &row : rows)
                      {
                          require(row.size() == width, "Inconsistent connectivity row sizes.");
                          values = std::copy(row.begin(), row.end(), values);
                      }
                      return owned(std::move(result));
                  });
}

torchfea_status torchfea_function_ElementDefinition_get_material(const torchfea_handle_element_definition *p_element,
                                                                 const char *p_name,
                                                                 torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          required(p_element).m_value->get_materials().at(name(p_name))};
                  });
}

torchfea_status torchfea_function_ElementDefinition_get_type(const torchfea_handle_element_definition *p_definition,
                                                             const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

void torchfea_destroy_ElementDefinition(torchfea_handle_element_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_ElementDefinition_add_material(torchfea_handle_element_definition *p_element,
                                                                 const torchfea_handle_material_definition *p_material,
                                                                 const char *p_name, int32_t p_restricted,
                                                                 const int64_t *p_rows, size_t p_count)
{
    return invoke_api(
        [&]
        {
            require(p_restricted || !p_count, "Unexpected rows for a full-block material.");
            editable_block(p_element).add_material(required(p_material).m_value, name(p_name),
                                                   p_restricted ? std::optional{indices(p_rows, p_count)}
                                                                : std::nullopt);
        });
}

torchfea_status torchfea_function_ElementDefinition_get_material_count(
    const torchfea_handle_element_definition *p_element, size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_element).m_value->get_materials().size(); });
}

torchfea_status torchfea_function_ElementDefinition_get_material_name(
    const torchfea_handle_element_definition *p_element, size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_element).m_value->get_materials(), p_index); });
}

torchfea_status torchfea_function_ElementDefinition_get_material_indices(
    const torchfea_handle_element_definition *p_element, const char *p_name, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &block = *required(p_element).m_value;
                      block.get_materials().at(name(p_name));
                      const auto it = block.get_material_element_indices().find(p_name);
                      return it == block.get_material_element_indices().end()
                                 ? nullptr
                                 : owned(torch::tensor(it->second, torch::kLong));
                  });
}

torchfea_status torchfea_function_Element3D_get_surface_count(const torchfea_handle_element_3d *p_element,
                                                              size_t *p_out_count)
{
    return output(p_out_count,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Element3D>(p_element);
                      return value.get_surface_nodes().size();
                  });
}

torchfea_status torchfea_function_Element3D_get_surface_nodes(const torchfea_handle_element_3d *p_element,
                                                              size_t p_index, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Element3D>(p_element);
                      const auto faces = value.get_surface_nodes();
                      require(p_index < faces.size(), "Invalid local element face.");
                      const auto nodes = faces[p_index];
                      return owned(torch::tensor(c10::ArrayRef<int64_t>(nodes.data(), nodes.size()), torch::kLong));
                  });
}

torchfea_status torchfea_function_Element3D_get_local_rgc_indices(const torchfea_handle_element_3d *p_element,
                                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &element = borrow<const torchfea::Element3D>(p_element);
                      return owned(torchfea::BaseElement::index_tensor(element.get_local_rgc_indices()));
                  });
}

torchfea_status torchfea_function_Element3D_get_gaussian_points(const torchfea_handle_element_3d *p_element,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(borrow<const torchfea::Element3D>(p_element).get_gaussian_points()); });
}

torchfea_status torchfea_function_Element3D_get_definition(const torchfea_handle_element_3d *p_element,
                                                           torchfea_handle_element_definition **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &element = borrow<const torchfea::Element3D>(p_element);
                      return new torchfea_handle_element_definition{std::shared_ptr<const torchfea::ElementDefinition>(
                          element.shared_from_this(), &element.get_definition())};
                  });
}

torchfea_status torchfea_function_Element3D_get_nodal_volumes(const torchfea_handle_element_3d *p_component,
                                                              torchfea_handle_tensor **p_out_nodes,
                                                              torchfea_handle_tensor **p_out_volumes)
{
    return output_tensors(std::array{p_out_nodes, p_out_volumes},
                          [&]
                          {
                              const auto [nodes, volumes] = prepared_solid(p_component).get_nodal_volumes();
                              return std::array{nodes, volumes};
                          });
}

torchfea_status torchfea_function_Element3D_get_first_piola_stress_from_gradient(
    const torchfea_handle_element_3d *p_component, const torchfea_handle_tensor *p_F,
    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &solid = prepared_solid(p_component);
                      const auto &F = deformation_gradients(p_F);
                      require(F.size(0) == solid.get_num_elements() &&
                                  F.size(1) == solid.quadrature().m_weights.numel(),
                              "Gradient dimensions must match the element and integration point counts.");
                      return owned(solid.get_first_piola_stress_from_gradient(F));
                  });
}

torchfea_status torchfea_function_Element3D_get_material(const torchfea_handle_element_3d *p_element,
                                                         const char *p_name,
                                                         const torchfea_handle_materials_base **p_out_view)
{
    return output_view(p_out_view, [&]() -> auto &
                       { return borrow<const torchfea::Element3D>(p_element).get_material(name(p_name)); });
}

torchfea_status torchfea_function_Element3D_get_potential_energy(const torchfea_handle_element_3d *p_component,
                                                                 const torchfea_handle_tensor *p_displacement,
                                                                 torchfea_handle_tensor **p_out_energy)
{
    return output(p_out_energy,
                  [&]
                  {
                      const auto &component = prepared_solid(p_component);
                      return owned(component.get_potential_energy(tensor(p_displacement)));
                  });
}

torchfea_status torchfea_function_Element3D_get_force(const torchfea_handle_element_3d *p_component,
                                                      const torchfea_handle_tensor *p_displacement,
                                                      torchfea_handle_tensor **p_out_force_indices,
                                                      torchfea_handle_tensor **p_out_force_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values},
                          [&]
                          {
                              const auto &component = prepared_solid(p_component);
                              const auto response = component.get_force(tensor(p_displacement));
                              return std::array{response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_Element3D_get_force_and_tangent(const torchfea_handle_element_3d *p_component,
                                                                  const torchfea_handle_tensor *p_displacement,
                                                                  torchfea_handle_tensor **p_out_force_indices,
                                                                  torchfea_handle_tensor **p_out_force_values,
                                                                  torchfea_handle_tensor **p_out_indices,
                                                                  torchfea_handle_tensor **p_out_values)
{
    return output_tensors(std::array{p_out_force_indices, p_out_force_values, p_out_indices, p_out_values},
                          [&]
                          {
                              const auto &component = prepared_solid(p_component);
                              const auto response = component.get_force_and_tangent(tensor(p_displacement));
                              return std::array{response.m_force.m_indices.clone(), response.m_force.m_values.clone(),
                                                response.m_indices.clone(), response.m_values.clone()};
                          });
}

torchfea_status torchfea_function_Element3D_get_jacobian(const torchfea_handle_element_3d *p_component,
                                                         torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_jacobian()); });
}

torchfea_status torchfea_function_Element3D_get_gradients(const torchfea_handle_element_3d *p_component,
                                                          torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_gradients()); });
}

torchfea_status torchfea_function_Element3D_get_weights(const torchfea_handle_element_3d *p_component,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_weights()); });
}

torchfea_status torchfea_function_Element3D_get_shape_hessians(const torchfea_handle_element_3d *p_component,
                                                               torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_shape_hessians()); });
}

torchfea_status torchfea_function_Element3D_get_shape_functions(const torchfea_handle_element_3d *p_component,
                                                                torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(prepared_solid(p_component).get_shape_functions()); });
}

torchfea_status torchfea_function_Element3D_get_deformation_gradient(const torchfea_handle_element_3d *p_component,
                                                                     const torchfea_handle_tensor *p_displacement,
                                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(prepared_solid(p_component).get_deformation_gradient(tensor(p_displacement))); });
}

torchfea_status torchfea_function_Element3D_get_strain_energy_density(const torchfea_handle_element_3d *p_component,
                                                                      const torchfea_handle_tensor *p_displacement,
                                                                      torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(prepared_solid(p_component).get_strain_energy_density(tensor(p_displacement))); });
}

torchfea_status torchfea_function_Element3D_get_first_piola_stress(const torchfea_handle_element_3d *p_component,
                                                                   const torchfea_handle_tensor *p_displacement,
                                                                   torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(prepared_solid(p_component).get_first_piola_stress(tensor(p_displacement))); });
}

torchfea_status torchfea_function_Element3D_get_num_nodes_per_element(const torchfea_handle_element_3d *p_component,
                                                                      int64_t *p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::Element3D>(p_component);
                      return component.get_num_nodes_per_element();
                  });
}

torchfea_status torchfea_function_Element3D_get_num_elements(const torchfea_handle_element_3d *p_component,
                                                             int64_t *p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &component = borrow<const torchfea::Element3D>(p_component);
                      return component.get_num_elements();
                  });
}
} // extern "C"
