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
    void BaseElement::initialize_block(const ElementBlock &p_block, const Tensor &p_nodes, Tensor p_cells,
                                       const std::optional<MaterialRegion> &p_region, bool p_with_tangent)
    {
        m_material = make_material(p_block, p_region, p_nodes.device());
        nodes = p_nodes;
        _elems = std::move(p_cells);
        _indices_force = (3 * _elems.unsqueeze(-1) + at::arange(3, _elems.options())).flatten();
        _indices_matrix = Tensor{};
        _index_matrix_coalesce = Tensor{};
        if (p_with_tangent)
            prepare_stiffness();
    }

    Tensor BaseElement::potential_Energy(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix) const
    {
        auto energy = nodes.new_zeros({});
        const auto U = rotation_matrix ? RGC.matmul(*rotation_matrix) : RGC;
        const auto current = nodes + U;
        for (int64_t first_cell = 0; first_cell < _elems.size(0); first_cell += m_integration_batch_size)
        {
            const auto count = std::min(m_integration_batch_size, _elems.size(0) - first_cell);
            const auto cells = _elems.narrow(0, first_cell, count);
            energy = energy + evaluate(current.index({cells}), first_cell, false, false).m_energy.sum();
        }
        return energy;
    }

    std::vector<Tensor> BaseElement::structural_Force(const Tensor &RGC, const std::optional<Tensor> &rotation_matrix,
                                                     bool if_onlyforce) const
    {
        TORCH_CHECK(if_onlyforce || _indices_matrix.defined(), "The element was initialized for residual evaluation only");
        const auto U = rotation_matrix ? RGC.matmul(*rotation_matrix) : RGC;
        const auto current = nodes + U;
        const auto width = _elems.size(1);
        std::vector<Tensor> R_values;
        Tensor K_values;
        if (!if_onlyforce)
            K_values = nodes.new_zeros({_indices_matrix.size(1)});
        for (int64_t first_cell = 0; first_cell < _elems.size(0); first_cell += m_integration_batch_size)
        {
            const auto count = std::min(m_integration_batch_size, _elems.size(0) - first_cell);
            const auto cells = _elems.narrow(0, first_cell, count);
            const auto response = evaluate(current.index({cells}), first_cell, true, !if_onlyforce);
            auto Relement = response.m_residual.reshape({count, width, 3});
            if (rotation_matrix)
                Relement = Relement.matmul(rotation_matrix->t());
            R_values.push_back(Relement.flatten());
            if (if_onlyforce)
                continue;

            auto Ka_element = response.m_tangent;
            if (rotation_matrix)
                Ka_element = at::einsum("eaibj,mi,nj->eambn",
                                        {Ka_element.reshape({count, width, 3, width, 3}),
                                         *rotation_matrix, *rotation_matrix})
                                 .reshape_as(Ka_element);
            const auto offsets = _index_matrix_coalesce.narrow(0, first_cell, count);
            if (nodes.device().is_cpu() && Ka_element.scalar_type() == at::kDouble && !Ka_element.requires_grad())
                add_cell_tangent(offsets, Ka_element, K_values);
            else
            {
                const auto axes = at::arange(3, offsets.options());
                const auto slots = offsets.view({count, width, 1, width, 1}) +
                                   3 * axes.view({1, 1, 3, 1, 1}) + axes.view({1, 1, 1, 1, 3});
                K_values.index_add_(0, slots.flatten(), Ka_element.flatten());
            }
        }
        auto force = R_values.empty() ? nodes.new_empty({0}) : at::cat(R_values);
        if (if_onlyforce)
            return {_indices_force, std::move(force)};
        return {_indices_force, std::move(force), _indices_matrix, std::move(K_values)};
    }

    void BaseElement::prepare_stiffness()
    {
        const auto host_cells = _elems.cpu().contiguous();
        const auto cells = host_cells.accessor<int64_t, 2>();
        const auto count = cells.size(0);
        const auto width = cells.size(1);
        auto offsets = at::empty({count, width, width}, at::kLong);
        auto entry = offsets.accessor<int64_t, 3>();
        std::map<std::pair<int64_t, int64_t>, int64_t> pairs;
        for (int64_t cell = 0; cell < count; ++cell)
            for (int64_t row = 0; row < width; ++row)
                for (int64_t column = 0; column < width; ++column)
                {
                    const auto pair = pairs.try_emplace({cells[cell][row], cells[cell][column]}, 9 * pairs.size()).first;
                    entry[cell][row][column] = pair->second;
                }
        if (pairs.size() > std::numeric_limits<int>::max() / 9)
            throw std::length_error("Element tangent exceeds 32-bit sparse capacity");

        _indices_matrix = at::empty({2, static_cast<int64_t>(9 * pairs.size())}, at::kLong);
        auto indices = _indices_matrix.accessor<int64_t, 2>();
        for (const auto &[pair, first] : pairs)
            for (int64_t row = 0; row < 3; ++row)
                for (int64_t column = 0; column < 3; ++column)
                {
                    const auto slot = first + 3 * row + column;
                    indices[0][slot] = 3 * pair.first + row;
                    indices[1][slot] = 3 * pair.second + column;
                }
        _index_matrix_coalesce = offsets.to(nodes.device());
        _indices_matrix = _indices_matrix.to(nodes.device());
    }

    void BaseElement::add_cell_tangent(const Tensor &p_offsets, const Tensor &p_tangent, Tensor &p_values) const
    {
        const auto offsets = p_offsets.accessor<int64_t, 3>();
        const auto tangent = p_tangent.accessor<double, 3>();
        auto values = p_values.accessor<double, 1>();
        for (int64_t cell = 0; cell < offsets.size(0); ++cell)
            for (int64_t row = 0; row < offsets.size(1); ++row)
                for (int64_t column = 0; column < offsets.size(2); ++column)
                    for (int64_t row_axis = 0; row_axis < 3; ++row_axis)
                        for (int64_t column_axis = 0; column_axis < 3; ++column_axis)
                        {
                            const auto slot = offsets[cell][row][column] + 3 * row_axis + column_axis;
                            values[slot] += tangent[cell][3 * row + row_axis][3 * column + column_axis];
                        }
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
