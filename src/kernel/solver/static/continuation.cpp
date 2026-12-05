#include "solver/static/continuation.h"
#include <stdexcept>
namespace torchfea
{
    void Continuation::validate() const
    {
        if (!(m_initial > 0 && m_initial <= 1 && m_minimum > 0 && m_minimum <= m_maximum && m_maximum <= 1 &&
              m_cutback > 0 && m_cutback < 1 && m_growth >= 1 && m_max_cutbacks >= 0))
            throw std::invalid_argument("Invalid load continuation options");
    }
} // namespace torchfea
