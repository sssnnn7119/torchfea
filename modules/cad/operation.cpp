#include "cad/operation.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace torchfea::cad
{
    void CADOperation::validate() const
    {
        static const std::map<std::string, std::pair<size_t, size_t>> sizes{
            {"Box", {6, 0}},       {"Wedge", {7, 0}},    {"Cylinder", {7, 0}},  {"Sphere", {4, 0}},
            {"Cone", {8, 0}},      {"Torus", {5, 0}},    {"Fuse", {0, 2}},      {"Cut", {0, 2}},
            {"Intersect", {0, 2}}, {"Fragment", {0, 2}}, {"Translate", {3, 1}}, {"Rotate", {7, 1}},
            {"Dilate", {6, 1}},    {"Mirror", {4, 1}},   {"StepImport", {0, 0}}};
        const auto &type = this->m_type;
        const auto &v = this->m_values;
        const auto spec = sizes.find(type);
        if (spec == sizes.end() || spec->second != std::pair(v.size(), this->m_inputs.size()) ||
            (type == "StepImport") != !this->m_step.empty() ||
            !std::ranges::all_of(v, [](const double p_value) { return std::isfinite(p_value); }))
            throw std::invalid_argument("Invalid CAD feature: " + type);
        if (((type == "Box" || type == "Wedge") && (v[3] <= 0 || v[4] <= 0 || v[5] <= 0)) ||
            (type == "Wedge" && v[6] < 0) ||
            ((type == "Cylinder" || type == "Cone" || type == "Rotate") && v[3] == 0 && v[4] == 0 && v[5] == 0) ||
            (type == "Cylinder" && v[6] <= 0) || (type == "Sphere" && v[3] <= 0) ||
            (type == "Cone" && (v[6] < 0 || v[7] < 0 || v[6] == v[7])) ||
            (type == "Torus" && (v[4] <= 0 || v[3] <= v[4])) ||
            (type == "Dilate" && (v[3] == 0 || v[4] == 0 || v[5] == 0)) ||
            (type == "Mirror" && v[0] == 0 && v[1] == 0 && v[2] == 0))
            throw std::invalid_argument("Invalid geometry for " + type);
    }
}
