#include "common.h"

#include "part/elements/materials/arruda_boyce.h"
#include "part/elements/materials/gent.h"
#include "part/elements/materials/linear_elastic.h"
#include "part/elements/materials/mooney_rivlin.h"
#include "part/elements/materials/neo_hookean.h"
#include "part/elements/materials/neo_hookean_lnj.h"
#include "part/elements/materials/ogden.h"
#include "part/elements/materials/yeoh.h"

using namespace torchfea::detail;

extern "C"
{
torchfea_status torchfea_create_LinearElasticDefinition(const torchfea_handle_tensor *p_young,
                                                        const torchfea_handle_tensor *p_poisson,
                                                        torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          std::make_shared<torchfea::LinearElasticDefinition>(
                              torchfea::LinearElasticParameters(tensor(p_young), tensor(p_poisson)))};
                  });
}

torchfea_status torchfea_create_NeoHookeanDefinition(const torchfea_handle_tensor *p_mu,
                                                     const torchfea_handle_tensor *p_kappa,
                                                     torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::NeoHookeanDefinition>(
                          torchfea::NeoHookeanParameters(tensor(p_mu), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_NeoHookeanLnJDefinition(const torchfea_handle_tensor *p_mu,
                                                        const torchfea_handle_tensor *p_kappa,
                                                        torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          std::make_shared<torchfea::NeoHookeanLnJDefinition>(
                              torchfea::NeoHookeanLnJParameters(tensor(p_mu), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_MooneyRivlinDefinition(const torchfea_handle_tensor *p_c10,
                                                       const torchfea_handle_tensor *p_c01,
                                                       const torchfea_handle_tensor *p_kappa,
                                                       torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::MooneyRivlinDefinition>(
                          torchfea::MooneyRivlinParameters(tensor(p_c10), tensor(p_c01), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_YeohDefinition(const torchfea_handle_tensor *p_c1, const torchfea_handle_tensor *p_c2,
                                               const torchfea_handle_tensor *p_c3,
                                               const torchfea_handle_tensor *p_kappa,
                                               torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::YeohDefinition>(
                          torchfea::YeohParameters(tensor(p_c1), tensor(p_c2), tensor(p_c3), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_GentDefinition(const torchfea_handle_tensor *p_mu, const torchfea_handle_tensor *p_Jm,
                                               const torchfea_handle_tensor *p_kappa,
                                               torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::GentDefinition>(
                          torchfea::GentParameters(tensor(p_mu), tensor(p_Jm), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_create_ArrudaBoyceDefinition(const torchfea_handle_tensor *p_mu,
                                                      const torchfea_handle_tensor *p_N,
                                                      const torchfea_handle_tensor *p_kappa, int32_t p_abaqus_volume,
                                                      torchfea_handle_material_definition **p_out_material)
{
    return output(
        p_out_material,
        [&]
        {
            return new torchfea_handle_material_definition{std::make_shared<torchfea::ArrudaBoyceDefinition>(
                torchfea::ArrudaBoyceParameters(tensor(p_mu), tensor(p_N), tensor(p_kappa)), p_abaqus_volume != 0)};
        });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_abaqus_volume(
    const torchfea_handle_material_definition *p_definition, int32_t *p_out_enabled)
{
    return output(p_out_enabled,
                  [&] { return read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_abaqus_volume; });
}

torchfea_status torchfea_create_OgdenDefinition(const torchfea_handle_tensor *p_mu,
                                                const torchfea_handle_tensor *p_alpha,
                                                const torchfea_handle_tensor *p_kappa,
                                                torchfea_handle_material_definition **p_out_material)
{
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{std::make_shared<torchfea::OgdenDefinition>(
                          torchfea::OgdenParameters(tensor(p_mu), tensor(p_alpha), tensor(p_kappa)))};
                  });
}

torchfea_status torchfea_function_MaterialDefinition_get_type(const torchfea_handle_material_definition *p_definition,
                                                              const char **p_out_type)
{
    return output(p_out_type, [&] { return required(p_definition).m_value->get_type().data(); });
}

torchfea_status torchfea_function_LinearElasticDefinition_get_young(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::LinearElasticDefinition>(p_definition).m_parameters.m_E.clone()); });
}

torchfea_status torchfea_function_LinearElasticDefinition_get_poisson(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::LinearElasticDefinition>(p_definition).m_parameters.m_nu.clone()); });
}

torchfea_status torchfea_function_NeoHookeanDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                              torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::NeoHookeanDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_NeoHookeanDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::NeoHookeanDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_NeoHookeanLnJDefinition_get_mu(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::NeoHookeanLnJDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_NeoHookeanLnJDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value, [&]
        { return owned(read_record<torchfea::NeoHookeanLnJDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_MooneyRivlinDefinition_get_c10(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::MooneyRivlinDefinition>(p_definition).m_parameters.m_c10.clone()); });
}

torchfea_status torchfea_function_MooneyRivlinDefinition_get_c01(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::MooneyRivlinDefinition>(p_definition).m_parameters.m_c01.clone()); });
}

torchfea_status torchfea_function_MooneyRivlinDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value, [&]
        { return owned(read_record<torchfea::MooneyRivlinDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_c1(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_c1.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_c2(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_c2.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_c3(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_c3.clone()); });
}

torchfea_status torchfea_function_YeohDefinition_get_kappa(const torchfea_handle_material_definition *p_definition,
                                                           torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::YeohDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_GentDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::GentDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_GentDefinition_get_jm(const torchfea_handle_material_definition *p_definition,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&] { return owned(read_record<torchfea::GentDefinition>(p_definition).m_parameters.m_Jm.clone()); });
}

torchfea_status torchfea_function_GentDefinition_get_kappa(const torchfea_handle_material_definition *p_definition,
                                                           torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::GentDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                               torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_n(const torchfea_handle_material_definition *p_definition,
                                                              torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_parameters.m_N.clone()); });
}

torchfea_status torchfea_function_ArrudaBoyceDefinition_get_kappa(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
    return output(
        p_out_value,
        [&] { return owned(read_record<torchfea::ArrudaBoyceDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

torchfea_status torchfea_function_OgdenDefinition_get_mu(const torchfea_handle_material_definition *p_definition,
                                                         torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::OgdenDefinition>(p_definition).m_parameters.m_mu.clone()); });
}

torchfea_status torchfea_function_OgdenDefinition_get_alpha(const torchfea_handle_material_definition *p_definition,
                                                            torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::OgdenDefinition>(p_definition).m_parameters.m_alpha.clone()); });
}

torchfea_status torchfea_function_OgdenDefinition_get_kappa(const torchfea_handle_material_definition *p_definition,
                                                            torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&]
                  { return owned(read_record<torchfea::OgdenDefinition>(p_definition).m_parameters.m_kappa.clone()); });
}

void torchfea_destroy_MaterialDefinition(torchfea_handle_material_definition *p_handle)
{
    delete p_handle;
}

torchfea_status torchfea_function_MaterialsBase_strain_energy_density_C3(
    const torchfea_handle_materials_base *p_component, const torchfea_handle_tensor *p_F,
    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value,
                  [&]
                  {
                      const auto &material = borrow<const torchfea::MaterialsBase>(p_component);
                      return owned(material.strain_energy_density_C3(deformation_gradients(p_F)));
                  });
}

torchfea_status torchfea_function_MaterialsBase_material_Constitutive_C3(
    const torchfea_handle_materials_base *p_component, const torchfea_handle_tensor *p_F, int32_t p_tangent,
    torchfea_handle_tensor **p_out_stress, torchfea_handle_tensor **p_out_tangent)
{
    return output_tensors(
        std::array{p_out_stress, p_out_tangent},
        [&]
        {
            const auto &material = borrow<const torchfea::MaterialsBase>(p_component);
            const auto [stress, tangent] =
                material.material_Constitutive_C3(deformation_gradients(p_F), p_tangent != 0);
            return std::array{stress, p_tangent ? tangent : torch::Tensor{}};
        },
        !p_tangent);
}

torchfea_status torchfea_function_LinearElastic_get_parameters(const torchfea_handle_materials_base *p_material,
                                                               torchfea_handle_tensor **p_out_young,
                                                               torchfea_handle_tensor **p_out_poisson)
{
    return output_tensors(std::array{p_out_young, p_out_poisson},
                          [&]
                          {
                              const auto params = material_view<torchfea::LinearElastic>(p_material).get_parameters();
                              return std::array{params.m_E, params.m_nu};
                          });
}

torchfea_status torchfea_function_NeoHookean_get_parameters(const torchfea_handle_materials_base *p_material,
                                                            torchfea_handle_tensor **p_out_mu,
                                                            torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::NeoHookean>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_kappa};
                          });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_parameters(const torchfea_handle_materials_base *p_material,
                                                               torchfea_handle_tensor **p_out_mu,
                                                               torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::NeoHookeanLnJ>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_kappa};
                          });
}

torchfea_status torchfea_function_MooneyRivlin_get_parameters(const torchfea_handle_materials_base *p_material,
                                                              torchfea_handle_tensor **p_out_c10,
                                                              torchfea_handle_tensor **p_out_c01,
                                                              torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_c10, p_out_c01, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::MooneyRivlin>(p_material).get_parameters();
                              return std::array{params.m_c10, params.m_c01, params.m_kappa};
                          });
}

torchfea_status torchfea_function_Yeoh_get_parameters(const torchfea_handle_materials_base *p_material,
                                                      torchfea_handle_tensor **p_out_c1,
                                                      torchfea_handle_tensor **p_out_c2,
                                                      torchfea_handle_tensor **p_out_c3,
                                                      torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_c1, p_out_c2, p_out_c3, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::Yeoh>(p_material).get_parameters();
                              return std::array{params.m_c1, params.m_c2, params.m_c3, params.m_kappa};
                          });
}

torchfea_status torchfea_function_Gent_get_parameters(const torchfea_handle_materials_base *p_material,
                                                      torchfea_handle_tensor **p_out_mu,
                                                      torchfea_handle_tensor **p_out_jm,
                                                      torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_jm, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::Gent>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_Jm, params.m_kappa};
                          });
}

torchfea_status torchfea_function_ArrudaBoyce_get_parameters(const torchfea_handle_materials_base *p_material,
                                                             torchfea_handle_tensor **p_out_mu,
                                                             torchfea_handle_tensor **p_out_n,
                                                             torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_n, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::ArrudaBoyce>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_N, params.m_kappa};
                          });
}

torchfea_status torchfea_function_Ogden_get_parameters(const torchfea_handle_materials_base *p_material,
                                                       torchfea_handle_tensor **p_out_mu,
                                                       torchfea_handle_tensor **p_out_alpha,
                                                       torchfea_handle_tensor **p_out_kappa)
{
    return output_tensors(std::array{p_out_mu, p_out_alpha, p_out_kappa},
                          [&]
                          {
                              const auto params = material_view<torchfea::Ogden>(p_material).get_parameters();
                              return std::array{params.m_mu, params.m_alpha, params.m_kappa};
                          });
}

torchfea_status torchfea_function_LinearElastic_get_young(const torchfea_handle_materials_base *p_component,
                                                          torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::LinearElastic>(p_component).get_E()); });
}

torchfea_status torchfea_function_LinearElastic_get_poisson(const torchfea_handle_materials_base *p_component,
                                                            torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::LinearElastic>(p_component).get_nu()); });
}

torchfea_status torchfea_function_NeoHookean_get_mu(const torchfea_handle_materials_base *p_component,
                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookean>(p_component).get_mu()); });
}

torchfea_status torchfea_function_NeoHookean_get_kappa(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookean>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_mu(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookeanLnJ>(p_component).get_mu()); });
}

torchfea_status torchfea_function_NeoHookeanLnJ_get_kappa(const torchfea_handle_materials_base *p_component,
                                                          torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::NeoHookeanLnJ>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_MooneyRivlin_get_c10(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::MooneyRivlin>(p_component).get_c10()); });
}

torchfea_status torchfea_function_MooneyRivlin_get_c01(const torchfea_handle_materials_base *p_component,
                                                       torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::MooneyRivlin>(p_component).get_c01()); });
}

torchfea_status torchfea_function_MooneyRivlin_get_kappa(const torchfea_handle_materials_base *p_component,
                                                         torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::MooneyRivlin>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_Yeoh_get_c1(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_c1()); });
}

torchfea_status torchfea_function_Yeoh_get_c2(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_c2()); });
}

torchfea_status torchfea_function_Yeoh_get_c3(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_c3()); });
}

torchfea_status torchfea_function_Yeoh_get_kappa(const torchfea_handle_materials_base *p_component,
                                                 torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Yeoh>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_Gent_get_mu(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Gent>(p_component).get_mu()); });
}

torchfea_status torchfea_function_Gent_get_jm(const torchfea_handle_materials_base *p_component,
                                              torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Gent>(p_component).get_Jm()); });
}

torchfea_status torchfea_function_Gent_get_kappa(const torchfea_handle_materials_base *p_component,
                                                 torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Gent>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_ArrudaBoyce_get_mu(const torchfea_handle_materials_base *p_component,
                                                     torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::ArrudaBoyce>(p_component).get_mu()); });
}

torchfea_status torchfea_function_ArrudaBoyce_get_n(const torchfea_handle_materials_base *p_component,
                                                    torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::ArrudaBoyce>(p_component).get_N()); });
}

torchfea_status torchfea_function_ArrudaBoyce_get_kappa(const torchfea_handle_materials_base *p_component,
                                                        torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::ArrudaBoyce>(p_component).get_kappa()); });
}

torchfea_status torchfea_function_Ogden_get_mu(const torchfea_handle_materials_base *p_component,
                                               torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Ogden>(p_component).get_mu()); });
}

torchfea_status torchfea_function_Ogden_get_alpha(const torchfea_handle_materials_base *p_component,
                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Ogden>(p_component).get_alpha()); });
}

torchfea_status torchfea_function_Ogden_get_kappa(const torchfea_handle_materials_base *p_component,
                                                  torchfea_handle_tensor **p_out_value)
{
    return output(p_out_value, [&] { return owned(material_view<torchfea::Ogden>(p_component).get_kappa()); });
}
} // extern "C"
