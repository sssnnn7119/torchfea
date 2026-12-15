#include "common.h"

#include "part/elements/dimension3/element_3d.h"

struct torchfea_handle_surface_definition
{
    torchfea::SurfaceDefinition m_value;
};

using namespace torchfea::detail;

extern "C"
{
torchfea_status torchfea_create_PartDefinition(const torchfea_handle_tensor *p_nodes, const uint8_t p_order,
                                               torchfea_handle_part_definition **p_out_part)
{
    return output(p_out_part,
                  [&]
                  {
                      const auto &nodes = tensor(p_nodes);
                      require(nodes.dim() == 2 && nodes.size(1) == 3 && nodes.is_floating_point(),
                              "Expected nodes [n,3].");
                      return new torchfea_handle_part_definition{
                          torchfea::PartDefinition(torchfea::PartParameters(nodes), p_order)};
                  });
}

torchfea_status torchfea_function_PartDefinition_set_parameters(torchfea_handle_part_definition *p_part,
                                                                const torchfea_handle_tensor *p_nodes)
{
    return invoke_api(
        [&]
        {
            auto &parameters = required(p_part).m_value.m_parameters;
            const auto &nodes = tensor(p_nodes);
            require(nodes.sizes() == parameters.m_nodes.sizes() && nodes.is_floating_point(),
                    "Expected the source node shape.");
            parameters = torchfea::PartParameters(nodes);
        });
}

torchfea_status torchfea_function_PartDefinition_get_nodes(const torchfea_handle_part_definition *p_part,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(required(p_part).m_value.m_parameters.m_nodes.clone()); });
}

torchfea_status torchfea_function_PartDefinition_set_order(torchfea_handle_part_definition *p_part,
                                                           const uint8_t p_order)
{
    return invoke_api([&] { required(p_part).m_value.m_order = p_order; });
}

torchfea_status torchfea_function_PartDefinition_get_order(const torchfea_handle_part_definition *p_part,
                                                           uint8_t *p_out_order)
{
    return output(p_out_order, [&] { return required(p_part).m_value.m_order; });
}

torchfea_status torchfea_function_PartDefinition_set_element(torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             const torchfea_handle_element_definition *p_element)
{
    return invoke_api(
        [&]
        {
            const auto &block = required(p_element).m_value;
            auto &part = required(p_part).m_value;
            const auto count = part.m_parameters.m_nodes.size(0);
            for (const auto &row : block->m_elems)
            {
                for (const auto node : row)
                {
                    require(node >= 0 && node < count, "Node index outside the source mesh.");
                }
            }
            part.set_element(block, name(p_name));
        });
}

torchfea_status torchfea_function_PartDefinition_set_node_set(torchfea_handle_part_definition *p_part,
                                                              const char *p_name, const int64_t *p_members,
                                                              const size_t p_count)
{
    return invoke_api(
        [&]
        {
            auto &part = required(p_part).m_value;
            auto members = indices(p_members, p_count);
            for (const auto node : members)
            {
                require(node >= 0 && node < part.m_parameters.m_nodes.size(0), "Node outside the source mesh.");
            }
            part.set_node_set(std::move(members), name(p_name));
        });
}

torchfea_status torchfea_function_PartDefinition_get_node_set(const torchfea_handle_part_definition *p_part,
                                                              const char *p_name, torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor,
        [&] { return owned(torch::tensor(required(p_part).m_value.get_node_sets().at(name(p_name)), torch::kLong)); });
}

torchfea_status torchfea_function_PartDefinition_get_element_count(const torchfea_handle_part_definition *p_part,
                                                                   size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_part).m_value.get_elements().size(); });
}

torchfea_status torchfea_function_PartDefinition_get_element_name(const torchfea_handle_part_definition *p_part,
                                                                  const size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_part).m_value.get_elements(), p_index); });
}

torchfea_status torchfea_function_PartDefinition_get_node_set_count(const torchfea_handle_part_definition *p_part,
                                                                    size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_part).m_value.get_node_sets().size(); });
}

torchfea_status torchfea_function_PartDefinition_get_node_set_name(const torchfea_handle_part_definition *p_part,
                                                                   const size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_part).m_value.get_node_sets(), p_index); });
}

torchfea_status torchfea_function_PartDefinition_get_surface_count(const torchfea_handle_part_definition *p_part,
                                                                   size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_part).m_value.get_surfaces().size(); });
}

torchfea_status torchfea_function_PartDefinition_get_surface_name(const torchfea_handle_part_definition *p_part,
                                                                  const size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return entry_name(required(p_part).m_value.get_surfaces(), p_index); });
}

torchfea_status torchfea_function_PartDefinition_get_element(const torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             torchfea_handle_element_definition **p_out_element)
{
    return output(
        p_out_element, [&]
        { return new torchfea_handle_element_definition{required(p_part).m_value.get_elements().at(name(p_name))}; });
}

torchfea_status torchfea_create_SurfaceDefinition(torchfea_handle_surface_definition **p_out_surface)
{
    return output(p_out_surface, [&] { return new torchfea_handle_surface_definition{torchfea::SurfaceDefinition()}; });
}

torchfea_status torchfea_function_SurfaceDefinition_add_group(torchfea_handle_surface_definition *p_surface,
                                                              const char *p_block, const int64_t *p_rows,
                                                              size_t p_count, int64_t p_face)
{
    return invoke_api(
        [&]
        {
            require(p_face >= 0 && p_count, "Expected a nonempty group and a valid face number.");
            required(p_surface).m_value.m_groups.push_back({name(p_block), indices(p_rows, p_count), p_face});
        });
}

torchfea_status torchfea_function_SurfaceDefinition_get_group_count(const torchfea_handle_surface_definition *p_surface,
                                                                    size_t *p_out_count)
{
    return output(p_out_count, [&] { return required(p_surface).m_value.m_groups.size(); });
}

torchfea_status torchfea_function_SurfaceDefinition_get_element_name(
    const torchfea_handle_surface_definition *p_surface, size_t p_index, const char **p_out_name)
{
    return output(p_out_name, [&] { return required(p_surface).m_value.m_groups.at(p_index).m_element_name.c_str(); });
}

torchfea_status torchfea_function_SurfaceDefinition_get_indices(const torchfea_handle_surface_definition *p_surface,
                                                                size_t p_index, torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      return owned(torch::tensor(required(p_surface).m_value.m_groups.at(p_index).m_element_indices,
                                                 torch::kLong));
                  });
}

torchfea_status torchfea_function_SurfaceDefinition_get_face(const torchfea_handle_surface_definition *p_surface,
                                                             size_t p_index, int64_t *p_out_face)
{
    return output(p_out_face, [&] { return required(p_surface).m_value.m_groups.at(p_index).m_face; });
}

torchfea_status torchfea_function_PartDefinition_set_surface(torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             const torchfea_handle_surface_definition *p_surface)
{
    return invoke_api(
        [&]
        {
            required(p_part).m_value.set_surface(
                std::make_shared<torchfea::SurfaceDefinition>(required(p_surface).m_value), name(p_name));
        });
}

torchfea_status torchfea_function_PartDefinition_get_surface(const torchfea_handle_part_definition *p_part,
                                                             const char *p_name,
                                                             torchfea_handle_surface_definition **p_out_surface)
{
    return output(
        p_out_surface, [&]
        { return new torchfea_handle_surface_definition{*required(p_part).m_value.get_surfaces().at(name(p_name))}; });
}

torchfea_status torchfea_function_Part_get_surface(const torchfea_handle_part *p_part, const char *p_name,
                                                   const torchfea_handle_surface **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto & { return borrow<const torchfea::Part>(p_part).get_surface(name(p_name)); });
}

torchfea_status torchfea_function_Surface_get_definition(const torchfea_handle_surface *p_surface,
                                                         torchfea_handle_surface_definition **p_out_surface)
{
    return output(p_out_surface,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Surface>(p_surface);
                      return new torchfea_handle_surface_definition{value.get_definition()};
                  });
}

torchfea_status torchfea_function_Surface_get_triangle_mesh(const torchfea_handle_surface *p_surface,
                                                            torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &value = borrow<const torchfea::Surface>(p_surface);
                      return owned(value.get_triangle_mesh());
                  });
}

torchfea_status torchfea_function_Surface_get_group_count(const torchfea_handle_surface *p_component,
                                                          size_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Surface>(p_component).get_num_faces(); });
}

torchfea_status torchfea_function_Surface_get_connectivity(const torchfea_handle_surface *p_component, size_t p_index,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor,
        [&] { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_connectivity.clone()); });
}

torchfea_status torchfea_function_Surface_get_normals(const torchfea_handle_surface *p_component, size_t p_index,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_normals.clone()); });
}

torchfea_status torchfea_function_Surface_get_points(const torchfea_handle_surface *p_component, size_t p_index,
                                                     torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_points.clone()); });
}

torchfea_status torchfea_function_Surface_get_weights(const torchfea_handle_surface *p_component, size_t p_index,
                                                      torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_weights.clone()); });
}

torchfea_status torchfea_function_Surface_get_jacobian(const torchfea_handle_surface *p_component, size_t p_index,
                                                       torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&]
                  { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_jacobian.clone()); });
}

torchfea_status torchfea_function_Surface_get_det_jacobian(const torchfea_handle_surface *p_component, size_t p_index,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(
        p_out_tensor,
        [&] { return owned(borrow<const torchfea::Surface>(p_component).get_face(p_index).m_det_jacobian.clone()); });
}

void torchfea_destroy_SurfaceDefinition(torchfea_handle_surface_definition *p_handle)
{
    delete p_handle;
}

void torchfea_destroy_PartDefinition(torchfea_handle_part_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_Part_get_nodes(const torchfea_handle_part *p_part,
                                                 torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Part>(p_part).get_nodes()); });
}

torchfea_status torchfea_function_Part_get_reference_nodes(const torchfea_handle_part *p_part,
                                                           torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor, [&] { return owned(borrow<const torchfea::Part>(p_part).get_reference_nodes()); });
}

torchfea_status torchfea_function_PartDefinition_delete_element(torchfea_handle_part_definition *p_part,
                                                                const char *p_name)
{
    return invoke_api(
        [&]
        {
            if (!required(p_part).m_value.delete_element(name(p_name)))
            {
                throw std::out_of_range("Unknown element block.");
            }
        });
}

torchfea_status torchfea_function_PartDefinition_delete_node_set(torchfea_handle_part_definition *p_part,
                                                                 const char *p_name)
{
    return invoke_api(
        [&]
        {
            if (!required(p_part).m_value.delete_node_set(name(p_name)))
            {
                throw std::out_of_range("Unknown node set.");
            }
        });
}

torchfea_status torchfea_function_PartDefinition_delete_surface(torchfea_handle_part_definition *p_part,
                                                                const char *p_name)
{
    return invoke_api(
        [&]
        {
            if (!required(p_part).m_value.delete_surface(name(p_name)))
            {
                throw std::out_of_range("Unknown surface.");
            }
        });
}

torchfea_status torchfea_function_Part_get_node_count(const torchfea_handle_part *p_part, int64_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Part>(p_part).get_node_count(); });
}

torchfea_status torchfea_function_Part_get_node_set_count(const torchfea_handle_part *p_part, size_t *p_out_count)
{
    return output(p_out_count, [&] { return borrow<const torchfea::Part>(p_part).get_node_sets().size(); });
}

torchfea_status torchfea_function_Part_get_node_set_name(const torchfea_handle_part *p_part, size_t p_index,
                                                         const char **p_out_name)
{
    return output(p_out_name,
                  [&] { return entry_name(borrow<const torchfea::Part>(p_part).get_node_sets(), p_index); });
}

torchfea_status torchfea_function_Part_get_node_set(const torchfea_handle_part *p_part, const char *p_name,
                                                    torchfea_handle_tensor **p_out_tensor)
{
    return output(p_out_tensor,
                  [&]
                  {
                      const auto &nodes = borrow<const torchfea::Part>(p_part).get_node_set(name(p_name));
                      return owned(torch::tensor(nodes, torch::kLong));
                  });
}

torchfea_status torchfea_function_Part_get_surface_connectivity(const torchfea_handle_part *p_part, const char *p_name,
                                                                torchfea_handle_tensor **p_out_offsets,
                                                                torchfea_handle_tensor **p_out_nodes)
{
    return output_tensors(
        std::array{p_out_offsets, p_out_nodes},
        [&]
        {
            const auto faces = borrow<const torchfea::Part>(p_part).get_surface_connectivity(name(p_name));
            std::vector<int64_t> offsets{0};
            std::vector<int64_t> nodes;
            offsets.reserve(faces.size() + 1);
            for (const auto &face : faces)
            {
                nodes.insert(nodes.end(), face.begin(), face.end());
                offsets.push_back(static_cast<int64_t>(nodes.size()));
            }
            return std::array{torch::tensor(offsets, torch::kLong), torch::tensor(nodes, torch::kLong)};
        });
}

torchfea_status torchfea_function_Part_get_element(const torchfea_handle_part *p_part, const char *p_name,
                                                   const torchfea_handle_element_3d **p_out_view)
{
    return output_view(p_out_view,
                       [&]() -> auto &
                       {
                           return dynamic_cast<const torchfea::Element3D &>(
                               borrow<const torchfea::Part>(p_part).get_element(name(p_name)));
                       });
}
} // extern "C"
