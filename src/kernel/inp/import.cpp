#include "inp/import.h"

#include "controller.h"
#include "inp/mesh.h"

#include "model/elements/elements.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/elements/materials/neo_hookean.h"
#include "detail/element_label_rows.h"
#include "inp/text.h"

#include <algorithm>
#include <map>
#include <stdexcept>

namespace torchfea::inp
{
    namespace
    {
        template <class T> const T *last_property(const Material &p_material)
        {
            const auto values = p_material.m_content.select<T>();
            return values.empty() ? nullptr : values.back();
        }

        std::shared_ptr<MaterialsBase> import_material(const Material &p_material)
        {
            if (const auto *elastic = last_property<Elastic>(p_material))
            {
                return std::make_shared<LinearElastic>(elastic->m_young_modulus, elastic->m_poisson_ratio);
            }
            if (const auto *hyperelastic = last_property<Hyperelastic>(p_material);
                hyperelastic && hyperelastic->m_model == "NEO HOOKE")
            {
                const auto c10 = hyperelastic->m_constants.at(0);
                const auto d1 = hyperelastic->m_constants.at(1);
                if (d1 <= 0)
                {
                    throw std::invalid_argument("Solver import needs a compressible Neo-Hookean material.");
                }
                return std::make_shared<NeoHookean>(2 * c10, 2 / d1);
            }
            throw std::invalid_argument("Unsupported solver material '" + p_material.m_name + "'.");
        }

        void assign_sections(BaseElement &p_element, const torch::Tensor &p_labels, const Mesh &p_mesh,
                             const std::vector<const Material *> &p_materials, const std::string &p_part_name)
        {
            auto assigned = torch::zeros({p_labels.numel()}, torch::kBool);
            auto density = torch::zeros({p_labels.numel()}, torch::kDouble);
            for (size_t region = 0; region < p_mesh.m_sections.size(); ++region)
            {
                const auto &section = p_mesh.m_sections[region];
                const auto indices = torchfea::detail::element_label_rows(
                    p_labels, p_mesh.element_set_labels(section->m_element_set));
                if (!indices.numel())
                {
                    continue;
                }
                if (assigned.index({indices}).any().item<bool>())
                {
                    throw std::invalid_argument("Overlapping sections in part '" + p_part_name + "'.");
                }
                const auto material =
                    std::find_if(p_materials.begin(), p_materials.end(),
                                 [&](const auto *p_mat) { return p_mat->m_name == section->m_material; });
                if (material == p_materials.end())
                {
                    throw std::invalid_argument("Unknown material '" + section->m_material + "'.");
                }
                p_element.set_materials(import_material(**material), "material-" + std::to_string(region),
                                        indices);
                if (const auto *property = last_property<Density>(**material))
                {
                    density.index_put_({indices}, property->m_value);
                }
                assigned.index_put_({indices}, true);
            }
            if (!assigned.all().item<bool>())
            {
                throw std::invalid_argument("Unassigned solid section in part '" + p_part_name + "'.");
            }
            p_element.set_density(density);
        }

        void import_surfaces(torchfea::Part &p_part, const Mesh &p_mesh)
        {
            for (const auto &surface : p_mesh.m_surfaces)
            {
                if (surface->m_surface_type != "ELEMENT")
                {
                    continue;
                }
                std::vector<std::pair<torch::Tensor, int64_t>> faces;
                for (const auto &entry : surface->m_entries)
                {
                    if (!text::upper(entry.m_face).starts_with('S'))
                    {
                        throw std::invalid_argument("Solver import requires numbered solid faces.");
                    }
                    const auto ids = !entry.m_target.empty() && entry.m_target.find_first_not_of(
                                                                    "0123456789") == entry.m_target.npos
                                         ? torch::tensor({text::integer(entry.m_target)}, torch::kLong)
                                         : p_mesh.element_set_labels(entry.m_target);
                    faces.emplace_back(ids - 1, text::integer(entry.m_face.substr(1)) - 1);
                }
                p_part.add_surface_set(surface->m_name, faces);
            }
        }

        std::shared_ptr<torchfea::Part> import_part(const Part &p_part,
                                                    const std::vector<const Material *> &p_materials)
        {
            const Mesh source(p_part.m_content);
            const auto labels = source.get_node_labels();
            if (!labels.numel())
            {
                throw std::invalid_argument("Part '" + p_part.m_name + "' has no numeric nodes.");
            }
            const auto order = torch::argsort(labels);
            const auto sorted_labels = labels.index({order});
            const auto node_rows = [&](const torch::Tensor &p_original_labels) {
                const auto positions = torch::searchsorted(sorted_labels, p_original_labels.contiguous());
                if ((positions >= labels.size(0)).any().item<bool>() ||
                    (sorted_labels.index({positions}) != p_original_labels).any().item<bool>())
                {
                    throw std::invalid_argument("Unknown node label in part '" + p_part.m_name + "'.");
                }
                return order.index({positions});
            };
            const auto part_now = std::make_shared<torchfea::Part>(
                source.get_coordinates().to(c10::get_default_dtype_as_scalartype()));
            for (const auto &node_set : source.m_node_sets)
            {
                part_now->add_node_set(node_set->m_name, node_rows(source.node_set_labels(node_set->m_name)));
            }
            for (const auto *block : source.m_node_blocks)
            {
                if (block->m_node_set && !block->m_node_set->empty())
                {
                    part_now->add_node_set(*block->m_node_set,
                                           node_rows(source.node_set_labels(*block->m_node_set)));
                }
            }
            for (const auto &element_set : source.m_element_sets)
            {
                part_now->add_element_set(element_set->m_name,
                                          source.element_set_labels(element_set->m_name) - 1);
            }
            for (const auto *block : source.m_elements)
            {
                if (block->m_element_set && !block->m_element_set->empty())
                {
                    part_now->add_element_set(*block->m_element_set,
                                              source.element_set_labels(*block->m_element_set) - 1);
                }
            }
            std::map<std::string, std::vector<const Elements *>> blocks;
            for (const auto *block : source.m_elements)
            {
                blocks[block->m_element_type].push_back(block);
            }
            for (const auto &[element_type, group] : blocks)
            {
                std::vector<torch::Tensor> label_blocks;
                std::vector<torch::Tensor> connectivity_blocks;
                for (const auto *block : group)
                {
                    label_blocks.push_back(block->m_labels);
                    connectivity_blocks.push_back(block->m_connectivity);
                }
                const auto element_labels = torch::cat(label_blocks);
                const auto connectivity = torch::cat(connectivity_blocks);
                const auto element =
                    initialize_element(element_type, element_labels - 1, node_rows(connectivity));
                assign_sections(*element, element_labels, source, p_materials, p_part.m_name);
                part_now->add_element(element, element_type);
            }
            import_surfaces(*part_now, source);
            return part_now;
        }
    } // namespace

    std::shared_ptr<FEAController> import_controller(const RecordList &p_content, const bool p_create_instance)
    {
        const auto parts = p_content.select<Part>();
        if (parts.empty())
        {
            throw std::invalid_argument("The solver importer needs part-based solid meshes.");
        }
        const auto materials = p_content.select<Material>();
        auto assembly = std::make_shared<torchfea::Assembly>();
        for (const auto *part : parts)
        {
            assembly->add_part(import_part(*part, materials), part->m_name);
            if (p_create_instance)
            {
                assembly->add_instance(std::make_shared<torchfea::Instance>(part->m_name), part->m_name);
            }
        }
        auto controller = std::make_shared<FEAController>();
        controller->m_assembly = std::move(assembly);
        return controller;
    }
} // namespace torchfea::inp
