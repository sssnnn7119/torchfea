#include "torchfea/options.h"

#include "torchfea/detail/handle.h"
#include "torchfea/runtime.h"

namespace torchfea::cpp
{
    StaticOptions::StaticOptions()
    {
        detail::check(torchfea_options_static_default(this));
    }

    ContactOptions::ContactOptions()
    {
        detail::check(torchfea_options_contact_default(this));
    }

    ContactOptions ContactOptions::self_contact()
    {
        ContactOptions options;
        detail::check(torchfea_options_contact_self_default(&options));
        return options;
    }

    void Runtime::set_default_dtype(const torchfea_dtype p_dtype)
    {
        detail::check(torchfea_function_Runtime_set_default_dtype(p_dtype));
    }

    void Runtime::set_num_threads(const int p_thread_count)
    {
        detail::check(torchfea_function_Runtime_set_num_threads(p_thread_count));
    }
}  // namespace torchfea::cpp
