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
    } // namespace

    std::shared_ptr<BaseElement> initialize_element(const std::string &p_element_type,
                                                    const torch::Tensor &p_elems_index,
                                                    const torch::Tensor &p_elems)
    {
        static constexpr std::array<std::string_view, 6> class_names{"C3D4",  "C3D10", "C3D6",
                                                                     "C3D15", "C3D8",  "C3D20"};
        static constexpr std::array classes{&construct_element<C3D4>, &construct_element<C3D10>,
                                            &construct_element<C3D6>, &construct_element<C3D15>,
                                            &construct_element<C3D8>, &construct_element<C3D20>};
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
