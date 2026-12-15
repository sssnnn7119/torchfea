#include "inp/material.h"

#include "inp/text.h"
#include "part/elements/materials/arruda_boyce.h"
#include "part/elements/materials/gent.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/mooney_rivlin.h"
#include "part/elements/materials/neo_hookean.h"
#include "part/elements/materials/neo_hookean_lnj.h"
#include "part/elements/materials/ogden.h"
#include "part/elements/materials/yeoh.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace torchfea::inp
{
    namespace
    {
        /// Expand I1^i - 3^i around I1 = 3. The native Abaqus eight-chain
        /// potential has a different volume penalty from the TorchFEA model.
        std::vector<double> arruda_coefficients(const double p_mu, const double p_N, const double p_d1)
        {
            TORCH_CHECK(p_mu > 0. && p_N > 0., "ArrudaBoyce requires positive mu and N.");
            const auto a1 = p_mu / 2.;
            const auto a2 = p_mu / (20. * p_N);
            const auto a3 = 11. * p_mu / (1050. * std::pow(p_N, 2));
            const auto a4 = 19. * p_mu / (7000. * std::pow(p_N, 3));
            const auto a5 = 519. * p_mu / (673750. * std::pow(p_N, 4));
            return {a1 + 6 * a2 + 27 * a3 + 108 * a4 + 405 * a5,
                    a2 + 9 * a3 + 54 * a4 + 270 * a5,
                    a3 + 12 * a4 + 90 * a5,
                    a4 + 15 * a5,
                    a5,
                    p_d1,
                    0.,
                    0.,
                    0.,
                    0.};
        }
    } // namespace

    std::pair<std::string, std::vector<torch::Tensor>> material_fields(const MaterialsBase &p_material)
    {
        if (const auto *law = dynamic_cast<const LinearElastic *>(&p_material))
        {
            const auto p = law->get_parameters();
            return {"LinearElastic", {p.m_E, p.m_nu}};
        }
        if (const auto *law = dynamic_cast<const NeoHookean *>(&p_material))
        {
            const auto p = law->get_parameters();
            return {"NeoHookean", {p.m_mu, p.m_kappa}};
        }
        if (const auto *law = dynamic_cast<const NeoHookeanLnJ *>(&p_material))
        {
            const auto p = law->get_parameters();
            return {"NeoHookeanLnJ", {p.m_mu, p.m_kappa}};
        }
        if (const auto *law = dynamic_cast<const MooneyRivlin *>(&p_material))
        {
            const auto p = law->get_parameters();
            return {"MooneyRivlin", {p.m_c10, p.m_c01, p.m_kappa}};
        }
        if (const auto *law = dynamic_cast<const Yeoh *>(&p_material))
        {
            const auto p = law->get_parameters();
            return {"Yeoh", {p.m_c1, p.m_c2, p.m_c3, p.m_kappa}};
        }
        if (const auto *law = dynamic_cast<const Gent *>(&p_material))
        {
            const auto p = law->get_parameters();
            return {"Gent", {p.m_mu, p.m_Jm, p.m_kappa}};
        }
        if (const auto *law = dynamic_cast<const ArrudaBoyce *>(&p_material))
        {
            const auto p = law->get_parameters();
            return {law->get_definition().m_abaqus_volume ? "ArrudaBoyceAbaqus" : "ArrudaBoyce",
                    {p.m_mu, p.m_N, p.m_kappa}};
        }
        if (const auto *law = dynamic_cast<const Ogden *>(&p_material))
        {
            const auto p = law->get_parameters();
            const auto mu = p.m_mu.flatten();
            const auto alpha = p.m_alpha.flatten();
            TORCH_CHECK(p.m_mu.dim() <= 1 && p.m_alpha.dim() <= 1 && mu.numel() == alpha.numel() && mu.numel() >= 1 &&
                            mu.numel() <= 6 && (alpha != 0).all().item<bool>(),
                        "INP requires one to six matching Ogden terms with nonzero exponents.");
            std::vector<torch::Tensor> fields;
            for (int64_t i = 0; i < mu.numel(); ++i)
            {
                fields.push_back(mu[i]);
                fields.push_back(alpha[i]);
            }
            fields.push_back(p.m_kappa);
            return {"Ogden", std::move(fields)};
        }
        throw std::invalid_argument("Unsupported material in INP export.");
    }

    std::unique_ptr<Material> export_material(const std::string &p_name, const std::string &p_type,
                                              const std::vector<double> &p_values)
    {
        auto material = std::make_unique<Material>(p_name);
        auto &body = material->m_content;
        if (p_type == "LinearElastic")
        {
            body.emplace<Elastic>(p_values.at(0), p_values.at(1));
            return material;
        }
        const auto kappa = p_values.back();
        TORCH_CHECK(kappa > 0. && std::isfinite(2. / kappa), "Expected positive hyperelastic bulk modulus.");
        auto constants = p_values;
        constants.back() = 2. / kappa;
        std::string model;
        int64_t order = 1;
        if (p_type == "NeoHookean")
        {
            TORCH_CHECK(constants[0] > 0., "Neo-Hookean shear modulus must be positive for INP export.");
            model = "NEO HOOKE";
            constants[0] /= 2.;
        }
        else if (p_type == "MooneyRivlin")
        {
            model = "MOONEY-RIVLIN";
        }
        else if (p_type == "Yeoh")
        {
            model = "YEOH";
            constants.resize(6, 0.);
        }
        else if (p_type == "Ogden")
        {
            model = "OGDEN";
            order = static_cast<int64_t>(constants.size() / 2);
            constants.resize(3 * order, 0.);
        }
        else if (p_type == "ArrudaBoyceAbaqus")
        {
            TORCH_CHECK(constants[0] > 0. && constants[1] > 0., "ArrudaBoyce requires positive mu and N.");
            model = "ARRUDA-BOYCE";
            constants[1] = std::sqrt(constants[1]);
        }
        else if (p_type == "ArrudaBoyce")
        {
            model = "REDUCED POLYNOMIAL";
            order = 5;
            constants = arruda_coefficients(p_values[0], p_values[1], 2. / kappa);
        }
        else
        {
            TORCH_CHECK(p_type == "NeoHookeanLnJ" || p_type == "Gent", "Unknown user material.");
            TORCH_CHECK(p_values[0] > 0. && p_values[1] > 0., "Expected positive UHYPER constants.");
            model = "USER";
            constants = p_values;
        }
        body.emplace<Hyperelastic>(model, order, std::move(constants));
        return material;
    }

    std::shared_ptr<const MaterialDefinition> import_material(const Material &p_material)
    {
        const auto scalar = [](const double p_value) { return torch::tensor(p_value, torch::kDouble); };
        const auto elastic = p_material.m_content.select<Elastic>();
        if (!elastic.empty())
        {
            return std::make_shared<LinearElasticDefinition>(LinearElasticParameters(
                scalar(elastic.back()->m_young_modulus), scalar(elastic.back()->m_poisson_ratio)));
        }
        const auto records = p_material.m_content.select<Hyperelastic>();
        if (records.size() != 1)
        {
            throw std::invalid_argument("Expected a single supported material law in " + p_material.m_name);
        }
        const auto &record = *records.front();
        const auto model = text::upper(record.m_model);
        const auto name = text::upper(p_material.m_name);
        const auto &c = record.m_constants;
        const auto check = [&](const size_t p_length, const size_t p_optional = 0)
        {
            if (c.size() < p_length - p_optional || c.size() > p_length ||
                !std::all_of(c.begin(), c.end(), [](const double p_x) { return std::isfinite(p_x); }))
            {
                throw std::invalid_argument("Invalid or temperature-dependent " + model + " constants.");
            }
        };
        const auto bulk = [&](const size_t p_index)
        {
            if (c.at(p_index) <= 0. || !std::isfinite(2. / c[p_index]) ||
                std::any_of(c.begin() + p_index + 1, c.end(), [](const double p_d) { return p_d != 0.; }))
            {
                throw std::invalid_argument("Expected positive D1 and zero higher volume coefficients.");
            }
            return scalar(2. / c[p_index]);
        };
        if (model == "NEO HOOKE" || (model == "REDUCED POLYNOMIAL" && record.m_order == 1))
        {
            // Abaqus/CAE decks may pad a Neo-Hookean row with unused zero fields.
            // bulk() rejects nonzero entries after D1.
            check(8, 6);
            if (c[0] <= 0.)
            {
                throw std::invalid_argument("Compressible Neo-Hookean import requires positive C10 and D1.");
            }
            return std::make_shared<NeoHookeanDefinition>(NeoHookeanParameters(scalar(2 * c[0]), bulk(1)));
        }
        if (model == "MOONEY-RIVLIN" || (model == "POLYNOMIAL" && record.m_order == 1))
        {
            check(3);
            return std::make_shared<MooneyRivlinDefinition>(
                MooneyRivlinParameters(scalar(c[0]), scalar(c[1]), bulk(2)));
        }
        if (model == "YEOH" || (model == "REDUCED POLYNOMIAL" && record.m_order == 3))
        {
            check(6, 2);
            return std::make_shared<YeohDefinition>(YeohParameters(scalar(c[0]), scalar(c[1]), scalar(c[2]), bulk(3)));
        }
        if (model == "OGDEN" && record.m_order >= 1 && record.m_order <= 6)
        {
            const auto count = static_cast<size_t>(record.m_order);
            check(3 * count, count - 1);
            std::vector<double> mu, alpha;
            for (size_t i = 0; i < count; ++i)
            {
                if (c[2 * i + 1] == 0.)
                {
                    throw std::invalid_argument("Ogden exponents must be nonzero.");
                }
                mu.push_back(c[2 * i]);
                alpha.push_back(c[2 * i + 1]);
            }
            return std::make_shared<OgdenDefinition>(OgdenParameters(
                torch::tensor(mu, torch::kDouble), torch::tensor(alpha, torch::kDouble), bulk(2 * count)));
        }
        if (model == "ARRUDA-BOYCE")
        {
            check(3);
            if (c[0] <= 0. || c[1] <= 0. || !std::isfinite(c[1] * c[1]))
            {
                throw std::invalid_argument("Expected positive Arruda-Boyce mu and limiting stretch.");
            }
            return std::make_shared<ArrudaBoyceDefinition>(
                ArrudaBoyceParameters(scalar(c[0]), scalar(c[1] * c[1]), bulk(2)), true);
        }
        if (model == "REDUCED POLYNOMIAL" && record.m_order == 5)
        {
            check(10, 4);
            const auto a5 = c[4];
            const auto a4 = c[3] - 15 * a5;
            const auto a3 = c[2] - 12 * a4 - 90 * a5;
            const auto a2 = c[1] - 9 * a3 - 54 * a4 - 270 * a5;
            const auto mu = 2. * (c[0] - 6 * a2 - 27 * a3 - 108 * a4 - 405 * a5);
            if (a2 > 0. && mu > 0.)
            {
                const auto N = mu / (20. * a2);
                const auto expected = arruda_coefficients(mu, N, c[5]);
                if (std::equal(c.begin(), c.end(), expected.begin(), [](const double p_a, const double p_b)
                               { return std::abs(p_a - p_b) <= 1.e-9 * std::abs(p_b); }))
                {
                    return std::make_shared<ArrudaBoyceDefinition>(
                        ArrudaBoyceParameters(scalar(mu), scalar(N), bulk(5)));
                }
            }
        }
        if (model == "USER" && std::string_view(name).starts_with("TF_NEOHOOKEANLNJ_"))
        {
            check(2);
            return std::make_shared<NeoHookeanLnJDefinition>(NeoHookeanLnJParameters(scalar(c[0]), scalar(c[1])));
        }
        if (model == "USER" && std::string_view(name).starts_with("TF_GENT_"))
        {
            check(3);
            return std::make_shared<GentDefinition>(GentParameters(scalar(c[0]), scalar(c[1]), scalar(c[2])));
        }
        throw std::invalid_argument("Unsupported hyperelastic law " + model + " in " + p_material.m_name);
    }
} // namespace torchfea::inp
