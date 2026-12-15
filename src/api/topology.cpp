#include "common.h"

#ifdef TORCHFEA_ENABLE_TOPOLOGY
#include "topology/fskew_penalty.h"
#include "topology/weighted_material.h"
#endif

using namespace torchfea::detail;

namespace
{
#ifndef TORCHFEA_ENABLE_TOPOLOGY
    /// Reports an unavailable optional module through the same ABI in all builds.
    /// @param[out] p_out Requested handle or data pointer, cleared on failure.
    /// @return Module availability error.
    template <class T> torchfea_status topology_disabled(T **p_out)
    {
        if (p_out)
        {
            *p_out = nullptr;
        }
        return fail(TORCHFEA_RUNTIME_ERROR, "TorchFEA was built without topology support.");
    }
#endif
} // namespace

extern "C"
{
torchfea_status torchfea_create_WeightedMaterialDefinition(const torchfea_handle_material_definition *p_material,
                                                           const torchfea_handle_tensor *p_material_ratio,
                                                           torchfea_handle_material_definition **p_out_material)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_material,
                  [&]
                  {
                      return new torchfea_handle_material_definition{
                          std::make_shared<torchfea::topology::WeightedMaterialDefinition>(
                              required(p_material).m_value,
                              torchfea::topology::WeightedMaterialParameters(tensor(p_material_ratio)))};
                  });
#else
    return topology_disabled(p_out_material);
#endif
}

torchfea_status torchfea_function_WeightedMaterialDefinition_get_material(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_material_definition **p_out_material)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_material,
                  [&]
                  {
                      const auto &definition =
                          read_record<torchfea::topology::WeightedMaterialDefinition>(p_definition);
                      return new torchfea_handle_material_definition{definition.m_material_def};
                  });
#else
    return topology_disabled(p_out_material);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_material(const torchfea_handle_materials_base *p_material,
                                                                const torchfea_handle_materials_base **p_out_view)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output_view(p_out_view, [&]() -> auto &
                       { return material_view<torchfea::topology::WeightedMaterial>(p_material).get_material(); });
#else
    return topology_disabled(p_out_view);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_volume_fraction(const torchfea_handle_materials_base *p_material,
                                                                       const torchfea_handle_tensor *p_density,
                                                                       torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &material = material_view<torchfea::topology::WeightedMaterial>(p_material);
                      return owned(material.get_volume_fraction(tensor(p_density)));
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_create_FSkewPenaltyDefinition(const torchfea_handle_tensor *p_penalty_factor,
                                                       torchfea_handle_element_energy_definition **p_out_energy)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_energy,
                  [&]
                  {
                      return new torchfea_handle_element_energy_definition{
                          std::make_shared<torchfea::topology::FSkewPenaltyDefinition>(
                              torchfea::topology::FSkewPenaltyParameters(tensor(p_penalty_factor)))};
                  });
#else
    return topology_disabled(p_out_energy);
#endif
}

torchfea_status torchfea_function_WeightedMaterialDefinition_get_material_ratio(
    const torchfea_handle_material_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = read_record<torchfea::topology::WeightedMaterialDefinition>(p_definition);
                      return owned(record.m_parameters.m_material_ratio.clone());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_parameters(const torchfea_handle_materials_base *p_material,
                                                                  torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = material_view<torchfea::topology::WeightedMaterial>(p_material);
                      return owned(record.get_parameters().m_material_ratio);
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_WeightedMaterial_get_material_ratio(const torchfea_handle_materials_base *p_material,
                                                                      torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = material_view<torchfea::topology::WeightedMaterial>(p_material);
                      return owned(record.get_material_ratio());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_FSkewPenaltyDefinition_get_penalty_factor(
    const torchfea_handle_element_energy_definition *p_definition, torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = read_record<torchfea::topology::FSkewPenaltyDefinition>(p_definition);
                      return owned(record.m_parameters.m_penalty_factor.clone());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_FSkewPenalty_get_parameters(const torchfea_handle_element_energy *p_energy,
                                                              torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = dynamic_cast<const torchfea::topology::FSkewPenalty &>(
                          borrow<const torchfea::ElementEnergy>(p_energy));
                      return owned(record.get_parameters().m_penalty_factor);
                  });
#else
    return topology_disabled(p_out_value);
#endif
}

torchfea_status torchfea_function_FSkewPenalty_get_penalty_factor(const torchfea_handle_element_energy *p_energy,
                                                                  torchfea_handle_tensor **p_out_value)
{
#ifdef TORCHFEA_ENABLE_TOPOLOGY
    return output(p_out_value,
                  [&]
                  {
                      const auto &record = dynamic_cast<const torchfea::topology::FSkewPenalty &>(
                          borrow<const torchfea::ElementEnergy>(p_energy));
                      return owned(record.get_penalty_factor());
                  });
#else
    return topology_disabled(p_out_value);
#endif
}
} // extern "C"
