#include "common.h"

#include "inp/inp.h"

struct torchfea_handle_fea_inp
{
    torchfea::inp::FeaInp m_value;
};

using namespace torchfea::detail;

extern "C"
{
torchfea_status torchfea_function_FeaInp_from_inp(const char *p_path, torchfea_handle_fea_inp **p_out_inp)
{
    return output(p_out_inp,
                  [&] { return new torchfea_handle_fea_inp{torchfea::inp::FeaInp::from_inp(path(p_path))}; });
}

torchfea_status torchfea_function_FeaInp_to_part(const torchfea_handle_fea_inp *p_inp, const char *p_name,
                                                 torchfea_handle_part_definition **p_out_part)
{
    return output(p_out_part,
                  [&] { return new torchfea_handle_part_definition{required(p_inp).m_value.to_part(name(p_name))}; });
}

torchfea_status torchfea_function_FeaInp_to_controller(const torchfea_handle_fea_inp *p_inp,
                                                       const int32_t p_create_instance,
                                                       torchfea_handle_fea_controller **p_out_controller)
{
    return output(p_out_controller,
                  [&]
                  {
                      require(p_create_instance == 0 || p_create_instance == 1, "Expected zero or one.");
                      return new torchfea_handle_fea_controller{
                          required(p_inp).m_value.to_controller(p_create_instance != 0)};
                  });
}

torchfea_status torchfea_function_FeaInp_from_controller(const torchfea_handle_fea_controller *p_controller,
                                                         torchfea_handle_fea_inp **p_out_inp)
{
    return output(p_out_inp,
                  [&]
                  {
                      return new torchfea_handle_fea_inp{
                          torchfea::inp::FeaInp::from_controller(*required(p_controller).m_value)};
                  });
}

torchfea_status torchfea_function_FeaInp_to_inp(const torchfea_handle_fea_inp *p_inp, const char *p_path)
{
    return invoke_api([&] { required(p_inp).m_value.to_inp(path(p_path)); });
}

torchfea_status torchfea_function_FeaInp_from_controller_with_options(
    const torchfea_handle_fea_controller *p_controller, const int32_t p_nlgeom, const double p_initial_increment,
    const double p_minimum_increment, const double p_maximum_increment, const int64_t p_maximum_increments,
    const int32_t p_native_interactions, torchfea_handle_fea_inp **p_out_inp)
{
    return output(p_out_inp,
                  [&]
                  {
                      require((p_nlgeom == 0 || p_nlgeom == 1) &&
                                  (p_native_interactions == 0 || p_native_interactions == 1),
                              "Expected zero or one for INP flags.");
                      return new torchfea_handle_fea_inp{torchfea::inp::FeaInp::from_controller(
                          *required(p_controller).m_value, p_nlgeom != 0, p_initial_increment, p_minimum_increment,
                          p_maximum_increment, p_maximum_increments, p_native_interactions != 0)};
                  });
}

void torchfea_destroy_FeaInp(torchfea_handle_fea_inp *p_handle)
{
    delete p_handle;
}
} // extern "C"
