#include "record.h"

#include "part/elements/dimension3/c3d10.h"
#include "part/elements/dimension3/c3d15.h"
#include "part/elements/dimension3/c3d20.h"
#include "part/elements/dimension3/c3d4.h"
#include "part/elements/dimension3/c3d6.h"
#include "part/elements/dimension3/c3d8.h"
#include "part/elements/materials/arruda_boyce.h"
#include "part/elements/materials/gent.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/mooney_rivlin.h"
#include "part/elements/materials/neo_hookean.h"
#include "part/elements/materials/neo_hookean_lnj.h"
#include "part/elements/materials/ogden.h"
#include "part/elements/materials/yeoh.h"

#include <unordered_set>

namespace torchfea::compat
{
    std::vector<int64_t> Record::indices() const
    {
        if (this->m_value.isInt())
        {
            return {this->m_value.toInt()};
        }
        if (this->m_value.isTensor())
        {
            const auto &tensor = this->m_value.toTensor();
            TORCH_CHECK(c10::isIntegralType(tensor.scalar_type(), false), "Expected integer mesh indices.");
            const auto values = tensor.to(torch::kLong).flatten().contiguous();
            if (values.numel() == 0)
            {
                return {};
            }
            const auto rows = values.accessor<int64_t, 1>();
            return {rows.data(), rows.data() + values.numel()};
        }
        TORCH_CHECK(this->m_value.isList(), "Expected a legacy index sequence.");
        std::vector<int64_t> result;
        for (const auto &entry : this->m_value.toListRef())
        {
            result.push_back(Record(entry).m_value.toInt());
        }
        return result;
    }

    namespace
    {
        /// @param[in] p_source Serialized material with legacy [quadrature,element] fields.
        /// @param[in] p_points Number of quadrature points per element.
        /// @return Constitutive definition with [element,quadrature] parameter fields.
        std::shared_ptr<const MaterialDefinition> convert_material(const Record &p_source, const int64_t p_points)
        {
            const auto field = [&](const std::string &p_name)
            {
                const auto value = p_source.tensor(p_name);
                // Linear elasticity uses direct broadcasting. Keep per-element vectors on the first axis.
                if (p_source.m_type == "LinearElastic" && value.dim() == 1 && value.numel() > 1 &&
                    value.numel() != p_points)
                {
                    return value.unsqueeze(1);
                }
                return value.dim() == 2 ? value.transpose(0, 1) : value;
            };
            const auto &type = p_source.m_type;
            if (type == "LinearElastic")
            {
                return std::make_shared<LinearElasticDefinition>(LinearElasticParameters(field("E"), field("nu")));
            }
            if (type == "NeoHookean")
            {
                return std::make_shared<NeoHookeanDefinition>(NeoHookeanParameters(field("_mu"), field("_kappa")));
            }
            if (type == "NeoHookeanLnJ")
            {
                return std::make_shared<NeoHookeanLnJDefinition>(
                    NeoHookeanLnJParameters(field("_mu"), field("_kappa")));
            }
            if (type == "MooneyRivlin")
            {
                return std::make_shared<MooneyRivlinDefinition>(
                    MooneyRivlinParameters(field("c10"), field("c01"), field("kappa")));
            }
            if (type == "Yeoh")
            {
                return std::make_shared<YeohDefinition>(
                    YeohParameters(field("c1"), field("c2"), field("c3"), field("kappa")));
            }
            if (type == "Gent")
            {
                return std::make_shared<GentDefinition>(GentParameters(field("mu"), field("Jm"), field("kappa")));
            }
            if (type == "ArrudaBoyce")
            {
                return std::make_shared<ArrudaBoyceDefinition>(
                    ArrudaBoyceParameters(field("mu"), field("N"), field("kappa")));
            }
            if (type == "Ogden")
            {
                return std::make_shared<OgdenDefinition>(OgdenParameters(field("mu"), field("alpha"), field("kappa")));
            }
            TORCH_CHECK(false, "Unsupported legacy material: ", type);
        }

        /// @tparam T Concrete solid definition.
        /// @param[in] p_rows Legacy zero-based connectivity.
        /// @return Block preserving the saved node order.
        template <class T> std::shared_ptr<ElementDefinition> make_block(const torch::Tensor &p_rows)
        {
            const auto rows = p_rows.accessor<int64_t, 2>();
            TORCH_CHECK(rows.size(1) == T::Model::m_num_nodes_per_elem, "Invalid legacy connectivity width.");
            std::vector<std::vector<int64_t>> connectivity;
            connectivity.reserve(rows.size(0));
            for (int64_t row = 0; row < rows.size(0); ++row)
            {
                connectivity.emplace_back(rows[row].data(), rows[row].data() + rows.size(1));
            }
            return std::make_shared<T>(std::move(connectivity));
        }

        /// @param[in] p_source Serialized solid block.
        /// @param[in] p_count Number of original element labels.
        /// @return Solid with its material names and block-local selections.
        std::shared_ptr<const ElementDefinition> convert_block(const Record &p_source, const size_t p_count)
        {
            const auto elems = p_source.get("_elems").m_value.toTensor();
            TORCH_CHECK(elems.dim() == 2 && c10::isIntegralType(elems.scalar_type(), false) &&
                            static_cast<size_t>(elems.size(0)) == p_count,
                        "Invalid legacy element connectivity.");
            const auto rows = elems.to(torch::kLong).contiguous();
            struct SolidType
            {
                int64_t m_points; ///< Number of quadrature points in the stored element family.
                std::shared_ptr<ElementDefinition> (*m_create)(const torch::Tensor &); ///< Connectivity decoder.
            };
            static const std::map<std::string, SolidType> solids{
                {"C3D4", {C3D4::m_num_gaussian, make_block<C3D4Definition>}},
                {"C3D6", {C3D6::m_num_gaussian, make_block<C3D6Definition>}},
                {"C3D8", {C3D8::m_num_gaussian, make_block<C3D8Definition>}},
                {"C3D10", {C3D10::m_num_gaussian, make_block<C3D10Definition>}},
                {"C3D15", {C3D15::m_num_gaussian, make_block<C3D15Definition>}},
                {"C3D20", {C3D20::m_num_gaussian, make_block<C3D20Definition>}}};
            const auto type = solids.find(p_source.m_type);
            TORCH_CHECK(type != solids.end(), "Unsupported legacy element: ", p_source.m_type);
            auto block = type->second.m_create(rows);
            std::map<std::string, std::vector<int64_t>> regions;
            for (const auto &[name, region] : p_source.items("material_element_indices"))
            {
                regions.emplace(name, region.indices());
            }
            for (const auto &[name, material] : p_source.items("materials"))
            {
                std::optional<std::vector<int64_t>> selection;
                auto region = regions.extract(name);
                if (!region.empty())
                {
                    selection = std::move(region.mapped());
                }
                block->add_material(convert_material(material, type->second.m_points), name, std::move(selection));
            }
            TORCH_CHECK(regions.empty(), "Unknown legacy material selection.");
            TORCH_CHECK(!block->get_materials().empty(), "Legacy element has no material: ", p_source.m_type);
            return block;
        }
    } // namespace

    PartDefinition convert_part(const Record &p_part)
    {
        TORCH_CHECK(p_part.m_type == "Part", "Unsupported legacy part: ", p_part.m_type);
        PartDefinition part(PartParameters(p_part.tensor("nodes")));
        std::vector<std::pair<std::string, std::vector<int64_t>>> blocks;
        for (const auto &[name, element] : p_part.items("elems"))
        {
            const auto &block = blocks.emplace_back(name, element.get("_elems_index").indices());
            part.set_element(convert_block(element, block.second.size()), name);
        }
        for (const auto &[name, nodes] : p_part.items("set_nodes"))
        {
            part.add_node_set(nodes.indices(), name);
        }

        // Old surfaces select labels across all blocks in registration order, then in row order.
        const auto surfaces = p_part.get("surfaces");
        for (const auto &[name, groups] : surfaces.items("_surface_dict"))
        {
            SurfaceDefinition surface;
            for (const auto &group : groups.m_value.toListRef())
            {
                const auto pair = Record(group).m_value.toList();
                TORCH_CHECK(pair.size() == 2, "Invalid legacy face group in ", name);
                const auto labels = Record(pair.get(0)).indices();
                const auto face = Record(pair.get(1)).m_value.toInt();
                const std::unordered_set<int64_t> selected(labels.begin(), labels.end());
                std::unordered_set<int64_t> matched;
                for (const auto &[block, ids] : blocks)
                {
                    std::vector<int64_t> rows;
                    for (size_t row = 0; row < ids.size(); ++row)
                    {
                        if (selected.contains(ids[row]))
                        {
                            rows.push_back(row);
                            matched.insert(ids[row]);
                        }
                    }
                    if (!rows.empty())
                    {
                        surface.m_groups.push_back({block, std::move(rows), face});
                    }
                }
                TORCH_CHECK(matched.size() == selected.size(), "Unknown element label on legacy surface: ", name);
            }
            part.add_surface(std::move(surface), name);
        }
        return part;
    }
} // namespace torchfea::compat
