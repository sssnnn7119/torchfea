#include "converters/inp.h"

#include "model/elements/elements.h"
#include "model/elements/materials/linear_elastic.h"
#include "model/elements/materials/neo_hookean.h"
#include "detail/inp_text.h"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace torchfea
{
    std::shared_ptr<FEAController> inp_to_controller(const inp::FEA_INP &p_inp, const bool p_create_instance)
    {
        const auto assembly_now = std::make_shared<Assembly>();
        if (p_inp.m_part.empty())
        {
            throw std::invalid_argument("The solver importer needs part-based solid meshes.");
        }
        for (const auto &source : p_inp.m_part)
        {
            const auto nodes = source.nodes();
            if (!nodes.size(0))
            {
                throw std::invalid_argument("Part '" + source.m_name + "' has no numeric nodes.");
            }
            const auto labels = nodes.select(1, 0).to(torch::kLong);
            const auto order = torch::argsort(labels);
            const auto sorted_labels = labels.index({order});
            const auto node_rows = [&](const torch::Tensor &p_original_labels) {
                const auto positions = torch::searchsorted(sorted_labels, p_original_labels.contiguous());
                if ((positions >= labels.size(0)).any().item<bool>() ||
                    (sorted_labels.index({positions}) != p_original_labels).any().item<bool>())
                {
                    throw std::invalid_argument("Unknown node label in part '" + source.m_name + "'.");
                }
                return order.index({positions});
            };
            const auto part_now =
                std::make_shared<Part>(nodes.slice(1, 1).to(c10::get_default_dtype_as_scalartype()).clone());
            for (const auto &node_set : source.m_node_sets)
            {
                part_now->add_node_set(node_set->m_name,
                                       node_rows(source.node_set_labels(node_set->m_name) - 1));
            }
            for (const auto &element_set : source.m_element_sets)
            {
                part_now->add_element_set(element_set->m_name,
                                          source.element_set_labels(element_set->m_name) - 1);
            }
            assembly_now->add_part(part_now, source.m_name);
            if (p_create_instance)
            {
                assembly_now->add_instance(std::make_shared<Instance>(source.m_name), source.m_name);
            }
            std::set<std::string> element_types;
            for (const auto &block : source.m_elements)
            {
                element_types.insert(block->m_element_type);
            }
            for (const auto &element_type : element_types)
            {
                std::vector<std::shared_ptr<inp::Elements>> blocks;
                for (const auto &block : source.m_elements)
                {
                    if (block->m_element_type == element_type)
                    {
                        blocks.push_back(block);
                    }
                }
                std::vector<torch::Tensor> label_blocks;
                std::vector<torch::Tensor> connectivity_blocks;
                for (const auto &block : blocks)
                {
                    label_blocks.push_back(block->m_labels);
                    connectivity_blocks.push_back(block->m_connectivity);
                }
                const auto element_labels = torch::cat(label_blocks);
                const auto connectivity = torch::cat(connectivity_blocks);
                const auto element =
                    initialize_element(element_type, element_labels - 1, node_rows(connectivity - 1));
                auto assigned = torch::zeros({element_labels.numel()}, torch::kBool);
                auto density = torch::zeros({element_labels.numel()}, torch::kDouble);
                for (size_t region = 0; region < source.m_sections.size(); ++region)
                {
                    const auto &section = source.m_sections[region];
                    const auto indices =
                        torch::nonzero(
                            torch::isin(element_labels, source.element_set_labels(section->m_element_set)))
                            .ravel();
                    if (!indices.numel())
                    {
                        continue;
                    }
                    if (assigned.index({indices}).any().item<bool>())
                    {
                        throw std::invalid_argument("Overlapping sections in part '" + source.m_name + "'.");
                    }
                    const auto material =
                        std::find_if(p_inp.m_material.begin(), p_inp.m_material.end(),
                                     [&](const auto &p_mat) { return p_mat.m_name == section->m_material; });
                    if (material == p_inp.m_material.end())
                    {
                        throw std::invalid_argument("Unknown material '" + section->m_material + "'.");
                    }
                    std::shared_ptr<Materials_Base> mat;
                    if (material->m_elastic)
                    {
                        mat = std::make_shared<LinearElastic>(material->m_elastic->m_young_modulus,
                                                              material->m_elastic->m_poisson_ratio);
                    }
                    else if (material->m_hyperelastic && material->m_hyperelastic->m_model == "NEO HOOKE")
                    {
                        const auto c10 = material->m_hyperelastic->m_constants.at(0);
                        const auto d1 = material->m_hyperelastic->m_constants.at(1);
                        if (d1 <= 0)
                        {
                            throw std::invalid_argument(
                                "Solver import needs a compressible Neo-Hookean material.");
                        }
                        mat = std::make_shared<NeoHookean>(2 * c10, 2 / d1);
                    }
                    else
                    {
                        throw std::invalid_argument("Unsupported solver material '" + material->m_name +
                                                    "'.");
                    }
                    element->set_materials(mat, "material-" + std::to_string(region), indices);
                    if (material->m_density)
                    {
                        density.index_put_({indices}, material->m_density->m_value);
                    }
                    assigned.index_put_({indices}, true);
                }
                if (!assigned.all().item<bool>())
                {
                    throw std::invalid_argument("Unassigned solid section in part '" + source.m_name + "'.");
                }
                element->density(density);
                part_now->add_element(element, element_type);
            }
            for (const auto &surface : source.m_surfaces)
            {
                if (surface->m_surface_type != "ELEMENT")
                {
                    continue;
                }
                std::vector<std::pair<torch::Tensor, int64_t>> faces;
                for (const auto &entry : surface->m_entries)
                {
                    if (!inp::detail::upper(entry.m_face).starts_with('S'))
                    {
                        throw std::invalid_argument("Solver import requires numbered solid faces.");
                    }
                    const auto ids = !entry.m_target.empty() && entry.m_target.find_first_not_of(
                                                                    "0123456789") == entry.m_target.npos
                                         ? torch::tensor({inp::detail::integer(entry.m_target)}, torch::kLong)
                                         : source.element_set_labels(entry.m_target);
                    faces.emplace_back(ids - 1, inp::detail::integer(entry.m_face.substr(1)) - 1);
                }
                part_now->add_surface_set(surface->m_name, faces);
            }
        }
        const auto controller = std::make_shared<FEAController>();
        controller->m_assembly = assembly_now;
        return controller;
    }
} // namespace torchfea
