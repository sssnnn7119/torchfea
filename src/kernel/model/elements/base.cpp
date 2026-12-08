#include "model/elements/base.h"
#include "model/elements/materials/base.h"
#include "model/elements/dimension3/brick.h"
#include "model/elements/dimension3/tetrahedral.h"
#include "model/elements/dimension3/wedge.h"
#include <algorithm>
#include <functional>
#include <limits>
#include <map>

namespace torchfea
{
    Serializable::Fields BaseElement::_serialize() const
    {
        return {{"_elems", this->m_elems},
                {"materials", this->m_material ? Serializable::_serialize_obj(this->m_material->_serialize()) : c10::IValue{}}};
    }

    void BaseElement::initialize_block(const ElementBlock &p_block, const Tensor &p_nodes, Tensor p_cells,
                                       const std::optional<MaterialRegion> &p_region, bool p_with_tangent)
    {
        this->m_material = make_material(p_block, p_region, p_nodes.device());
        this->m_nodes = p_nodes;
        this->m_elems = std::move(p_cells);
        this->m_indices_force = (3 * this->m_elems.transpose(0, 1).unsqueeze(1) + at::arange(3, this->m_elems.options()).view({1, 3, 1})).flatten();
        this->m_indices_matrix = Tensor{};
        this->m_index_matrix_coalesce = Tensor{};
        if (p_with_tangent)
            this->prepare_stiffness();
    }

    Tensor BaseElement::potential_Energy(const Tensor &p_RGC, const std::optional<Tensor> &p_rotation_matrix) const
    {
        const auto U = p_rotation_matrix ? p_RGC.matmul(*p_rotation_matrix) : p_RGC;
        return this->evaluate(U.index({this->m_elems}), 0, false, false).m_energy;
    }

    std::vector<Tensor> BaseElement::structural_Force(const Tensor &p_RGC, const std::optional<Tensor> &p_rotation_matrix,
                                                     bool p_if_onlyforce) const
    {
        TORCH_CHECK(p_if_onlyforce || this->m_indices_matrix.defined(), "The element was initialized for residual evaluation only");
        const auto U = p_rotation_matrix ? p_RGC.matmul(*p_rotation_matrix) : p_RGC;
        const auto result = this->evaluate(U.index({this->m_elems}), 0, true, !p_if_onlyforce);
        auto Relement = result.m_residual;
        if (p_rotation_matrix)
            Relement = at::einsum("mj,aje->ame", {*p_rotation_matrix, Relement});
        if (p_if_onlyforce)
            return {this->m_indices_force, Relement.flatten()};
        auto Ka_element = result.m_tangent;
        if (p_rotation_matrix)
            Ka_element = at::einsum("mj,ajbke,nk->ambne", {*p_rotation_matrix, Ka_element, *p_rotation_matrix});
        const auto values = this->m_nodes.new_zeros({this->m_indices_matrix.size(1)})
                                .scatter_add(0, this->m_index_matrix_coalesce, Ka_element.flatten());
        return {this->m_indices_force, Relement.flatten(), this->m_indices_matrix, values};
    }

    void BaseElement::prepare_stiffness()
    {
        const auto dofs = 3 * this->m_elems.transpose(0, 1).unsqueeze(1) +
                          at::arange(3, this->m_elems.options()).view({1, 3, 1});
        if (!dofs.numel())
        {
            this->m_indices_matrix = at::empty({2, 0}, dofs.options());
            this->m_index_matrix_coalesce = at::empty({0}, dofs.options());
            return;
        }
        const auto stride = dofs.max().item<int64_t>() + 1;
        const auto element_count = this->m_elems.size(0);
        const auto keys = dofs.reshape({-1, 1, element_count}) * stride + dofs.reshape({1, -1, element_count});
        const auto index1 = keys.flatten();
        const auto index_sorted_matrix = index1.argsort();
        const auto index2 = index1.index({index_sorted_matrix});
        const auto [index_unique, coalesce, counts] = at::unique_consecutive(index2, true, false);
        auto inverse_index = at::zeros_like(index_sorted_matrix);
        inverse_index.index_put_({index_sorted_matrix}, at::arange(index_sorted_matrix.numel(), dofs.options()));
        this->m_index_matrix_coalesce = coalesce.index({inverse_index});
        this->m_indices_matrix = at::stack({at::floor_divide(index_unique, stride), at::remainder(index_unique, stride)});
    }

    namespace
    {
        struct ElementType
        {
            std::function<const ReferenceCell &()> m_rule;
            std::function<std::unique_ptr<BaseElement>(const ElementBlock &, const Tensor &,
                                                       const std::optional<MaterialRegion> &, bool)>
                m_create;
        };

        /// Links a solid's reference rule and its concrete constructor.
        /// @return Registered operations for the element type.
        template <class Element> ElementType element_type()
        {
            return {Element::rule, [](const ElementBlock &p_block, const Tensor &p_nodes,
                                      const std::optional<MaterialRegion> &p_region, bool p_with_tangent)
                    {
                        auto element = std::make_unique<Element>();
                        element->initialize(p_block, p_nodes, p_region, p_with_tangent);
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

    std::unique_ptr<BaseElement> make_element(const ElementBlock &p_block, const Tensor &p_nodes,
                                              const std::optional<MaterialRegion> &p_region, bool p_with_tangent)
    {
        return find_element_type(p_block.m_type).m_create(p_block, p_nodes, p_region, p_with_tangent);
    }

    const ReferenceCell &solid_reference_cell(const std::string &p_name)
    {
        return find_element_type(p_name).m_rule();
    }
} // namespace torchfea
