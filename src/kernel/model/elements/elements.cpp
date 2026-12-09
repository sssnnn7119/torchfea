#include "model/elements/elements.h"

#include "model/elements/dimension3/c3d4.h"
#include "model/elements/dimension3/c3d6.h"
#include "model/elements/dimension3/c3d8.h"
#include "model/elements/dimension3/c3d10.h"
#include "model/elements/dimension3/c3d15.h"
#include "model/elements/dimension3/c3d20.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>

namespace torchfea
{
    namespace
    {
        /// Calls the native constructor corresponding to a Python element class.
        template <class T>
        std::shared_ptr<BaseElement> construct_element(const torch::Tensor &p_elems_index,
                                                       const torch::Tensor &p_elems)
        {
            return std::make_shared<T>(p_elems_index, p_elems);
        }
        constexpr std::array<std::string_view, 6> class_names{"C3D4", "C3D10", "C3D6", "C3D15", "C3D8", "C3D20"};
        constexpr std::array classes{&construct_element<C3D4>, &construct_element<C3D10>,
                                     &construct_element<C3D6>, &construct_element<C3D15>,
                                     &construct_element<C3D8>, &construct_element<C3D20>};
        const std::array types{&typeid(C3D4), &typeid(C3D10), &typeid(C3D6), &typeid(C3D15),
                               &typeid(C3D8), &typeid(C3D20)};
    } // namespace

    std::string element_class_name(const BaseElement &p_element)
    {
        // RTTI objects can be duplicated across shared libraries; compare their type names.
        const std::string_view type = typeid(p_element).name();
        for (size_t i = 0; i < types.size(); ++i)
        {
            if (type == types[i]->name())
            {
                return std::string(class_names[i]);
            }
        }
        throw std::invalid_argument("Unregistered solid element type.");
    }

    std::shared_ptr<BaseElement> initialize_element(const std::string &p_element_type,
                                                    const torch::Tensor &p_elems_index,
                                                    const torch::Tensor &p_elems)
    {
        const auto index = std::find(class_names.begin(), class_names.end(), p_element_type);
        const auto element_class =
            index != class_names.end() ? classes[index - class_names.begin()] : nullptr;
        if (!element_class)
        {
            throw std::invalid_argument("Element type '" + p_element_type + "' is not recognized.");
        }
        const auto result = element_class(p_elems_index, p_elems);
        return result;
    }
} // namespace torchfea
