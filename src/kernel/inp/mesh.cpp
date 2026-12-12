#include "inp/mesh.h"

#include "inp/text.h"

#include <algorithm>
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
        /// @param[in] p_visiting Ancestor set names for cycle detection.
        /// @return Unique sorted Abaqus labels.
        template <class T, class Block>
        torch::Tensor _set_labels(const std::string &p_name, const std::vector<const T *> &p_sets,
                                  const std::vector<const Block *> &p_blocks,
                                  std::optional<std::string> Block::*p_set_name,
                                  const std::vector<std::string> &p_visiting = {})
        {
            if (std::find(p_visiting.begin(), p_visiting.end(), p_name) != p_visiting.end())
            {
                throw std::invalid_argument("Cyclic set reference: " + p_name);
            }
            std::set<int64_t> members;
            bool found = false;
            /// Adds resolved labels to the unique sorted selection.
            ///
            /// @param[in] p_labels CPU int64 label vector.
            const auto extend = [&members](const torch::Tensor &p_labels)
            {
                const auto labels = p_labels.accessor<int64_t, 1>();
                for (int64_t i = 0; i < p_labels.numel(); ++i)
                {
                    members.insert(labels[i]);
                }
            };
            for (const auto *block : p_blocks)
            {
                if (block->*p_set_name == p_name)
                {
                    found = true;
                    extend(block->m_labels);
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
                    extend(block->get_numeric_labels());
                }
                else
                {
                    for (const auto &member : block->m_members)
                    {
                        if (!member.empty() && member.find_first_not_of("0123456789") == member.npos)
                        {
                            members.insert(text::integer(member));
                        }
                        else
                        {
                            auto visiting = p_visiting;
                            visiting.push_back(p_name);
                            extend(_set_labels(member, p_sets, p_blocks, p_set_name, visiting));
                        }
                    }
                }
            }
            if (!found)
            {
                throw std::invalid_argument("Unknown set: " + p_name);
            }
            return torch::tensor(std::vector<int64_t>(members.begin(), members.end()), torch::kLong);
        }
    }  // namespace

    Mesh::Mesh(const RecordList &p_content)
        : m_node_blocks(p_content.select<Nodes>()), m_elements(p_content.select<Elements>()),
          m_node_sets(p_content.select<NodeSet>()), m_element_sets(p_content.select<ElementSet>()),
          m_surfaces(p_content.select<Surface>()), m_sections(p_content.select<SolidSection>())
    {
    }

    torch::Tensor Mesh::get_node_labels() const
    {
        std::vector<torch::Tensor> blocks;
        for (const auto *block : this->m_node_blocks)
        {
            blocks.push_back(block->m_labels);
        }
        return blocks.empty() ? torch::empty({0}, torch::kLong) : torch::cat(blocks);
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

    torch::Tensor Mesh::get_node_set_labels(const std::string &p_name) const
    {
        return _set_labels(p_name, this->m_node_sets, this->m_node_blocks, &Nodes::m_node_set);
    }

    torch::Tensor Mesh::get_element_set_labels(const std::string &p_name) const
    {
        return _set_labels(p_name, this->m_element_sets, this->m_elements, &Elements::m_element_set);
    }
}  // namespace torchfea::inp
