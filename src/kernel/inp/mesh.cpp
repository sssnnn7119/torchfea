#include "inp/mesh.h"

#include "inp/text.h"

#include <set>
#include <stdexcept>

namespace torchfea::inp
{
    namespace
    {
        /// Resolves explicit labels, generated ranges and nested set references.
        ///
        /// @tparam T NodeSet or ElementSet record type.
        /// @tparam Block Corresponding Nodes or Elements record type.
        /// @param[in] p_name Set name to expand.
        /// @param[in] p_sets Typed set blocks for the part.
        /// @param[in] p_blocks Mesh blocks with implicit set membership.
        /// @param[in] p_set_name Optional set name on a mesh block.
        /// @param[in] p_visiting Ancestor set names along the current path.
        /// @return Unique sorted Abaqus labels.
        template <class T, class Block>
        std::set<int64_t> _set_labels(const std::string &p_name, const std::vector<const T *> &p_sets,
                                      const std::vector<const Block *> &p_blocks,
                                      std::optional<std::string> Block::*p_set_name,
                                      std::set<std::string> p_visiting = {})
        {
            if (!p_visiting.insert(p_name).second)
            {
                throw std::invalid_argument("Cyclic set reference: " + p_name);
            }
            std::set<int64_t> members;
            bool found = false;
            for (const auto *block : p_blocks)
            {
                if (block->*p_set_name == p_name)
                {
                    found = true;
                    const auto labels = block->m_labels.template accessor<int64_t, 1>();
                    for (int64_t i = 0; i < labels.size(0); ++i)
                    {
                        members.insert(labels[i]);
                    }
                }
            }
            for (const auto *block : p_sets)
            {
                if (block->m_name != p_name)
                {
                    continue;
                }
                found = true;
                if (block->m_generate)
                {
                    const auto labels = block->get_numeric_labels();
                    members.insert(labels.begin(), labels.end());
                    continue;
                }
                for (const auto &member : block->m_members)
                {
                    if (text::is_label(member))
                    {
                        members.insert(text::integer(member));
                    }
                    else
                    {
                        members.merge(_set_labels(member, p_sets, p_blocks, p_set_name, p_visiting));
                    }
                }
            }
            if (!found)
            {
                throw std::invalid_argument("Unknown set: " + p_name);
            }
            return members;
        }
    } // namespace

    Mesh::Mesh(const RecordList &p_content)
        : m_node_blocks(p_content.select<Nodes>()), m_elements(p_content.select<Elements>()),
          m_node_sets(p_content.select<NodeSet>()), m_element_sets(p_content.select<ElementSet>()),
          m_surfaces(p_content.select<Surface>()), m_sections(p_content.select<SolidSection>())
    {
    }

    std::vector<int64_t> Mesh::get_node_labels() const
    {
        std::vector<int64_t> result;
        for (const auto *block : this->m_node_blocks)
        {
            const auto labels = block->m_labels.accessor<int64_t, 1>();
            for (int64_t i = 0; i < labels.size(0); ++i)
            {
                result.push_back(labels[i]);
            }
        }
        return result;
    }

    torch::Tensor Mesh::get_coordinates() const
    {
        std::vector<torch::Tensor> blocks;
        for (const auto *block : this->m_node_blocks)
        {
            blocks.push_back(block->m_coordinates);
        }
        return blocks.empty() ? torch::empty({0, 3}, torch::kDouble) : torch::cat(blocks);
    }

    std::vector<int64_t> Mesh::get_node_set_labels(const std::string &p_name) const
    {
        const auto members = _set_labels(p_name, this->m_node_sets, this->m_node_blocks, &Nodes::m_node_set);
        return {members.begin(), members.end()};
    }

    std::vector<int64_t> Mesh::get_element_set_labels(const std::string &p_name) const
    {
        const auto members = _set_labels(p_name, this->m_element_sets, this->m_elements, &Elements::m_element_set);
        return {members.begin(), members.end()};
    }
} // namespace torchfea::inp
