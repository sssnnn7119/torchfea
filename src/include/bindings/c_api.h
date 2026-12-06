#pragma once
#include "torchfea.h"
#include <ATen/core/ivalue.h>

namespace torchfea
{
    /// Stores a native exception in the calling thread's public error buffer.
    torchfea_status set_api_error(const char *p_message, torchfea_status p_status);
    /// Invokes the synchronous callback supplied by the active Jacobian call.
    c10::IValue host_callback(int p_operation, const c10::IValue &p_value);
}
