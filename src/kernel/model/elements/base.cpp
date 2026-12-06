#include "model/elements/base.h"
#include "model/elements/materials/base.h"
#include "model/elements/dimension3/brick.h"
#include "model/elements/dimension3/tetrahedral.h"
#include "model/elements/dimension3/wedge.h"
#include <functional>
#include <map>

namespace torchfea
{
    void BaseElement::initialize_block(const ElementBlock &p_block, const Tensor &p_nodes, Tensor p_cells,
                                       const std::optional<MaterialRegion> &p_region)
    {
        m_material = make_material(p_block, p_region, p_nodes.device());
        initialize_connectivity(std::move(p_cells));
    }

    namespace
    {
        struct ElementType
        {
            std::function<const ReferenceCell &()> m_rule;
            std::function<std::unique_ptr<BaseElement>(const ElementBlock &, const Tensor &,
                                                       const std::optional<MaterialRegion> &)>
                m_create;
        };

        /// Links a solid's reference rule and its concrete constructor.
        /// @return Registered operations for the element type.
        template <class Element> ElementType element_type()
        {
            return {Element::rule, [](const ElementBlock &p_block, const Tensor &p_reference,
                                      const std::optional<MaterialRegion> &p_region)
                    {
                        auto element = std::make_unique<Element>();
                        element->initialize(p_block, p_reference, p_region);
                        return element;
                    }};
        }

        /// Finds the operations associated with a registered solid element type.
        /// @param[in] p_name Registered solid element name.
        /// @return Read-only entry in the element registry.
        const ElementType &find_element_type(const std::string &p_name)
        {
            static const std::map<std::string, ElementType> types{
                {"C3D4", element_type<C3D4>()}, {"C3D10", element_type<C3D10>()},
                {"C3D6", element_type<C3D6>()}, {"C3D15", element_type<C3D15>()},
                {"C3D8", element_type<C3D8>()}, {"C3D20", element_type<C3D20>()}};
            const auto found = types.find(p_name);
            if (found == types.end())
                throw std::invalid_argument("Unsupported element: " + p_name);
            return found->second;
        }
    } // namespace

    std::unique_ptr<BaseElement> make_element(const ElementBlock &p_block, const Tensor &p_reference,
                                              const std::optional<MaterialRegion> &p_region)
    {
        return find_element_type(p_block.m_type).m_create(p_block, p_reference, p_region);
    }

    const ReferenceCell &solid_reference_cell(const std::string &p_name)
    {
        return find_element_type(p_name).m_rule();
    }
} // namespace torchfea
