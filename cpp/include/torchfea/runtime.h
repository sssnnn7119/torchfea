#pragma once

#include <torchfea.h>

namespace torchfea::cpp
{
    /// Configures the shared LibTorch runtime through the public C API.
    class Runtime
    {
    public:
        /// Sets the process-wide default floating-point dtype before model construction.
        ///
        /// @param[in] p_dtype TORCHFEA_FLOAT64 or TORCHFEA_FLOAT32.
        static void set_default_dtype(torchfea_dtype p_dtype = TORCHFEA_FLOAT64);
        /// Sets the shared LibTorch CPU intra-operation thread count.
        ///
        /// @param[in] p_thread_count Positive number of threads.
        static void set_num_threads(int p_thread_count);
    };
}  // namespace torchfea::cpp
