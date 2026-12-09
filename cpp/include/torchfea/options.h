#pragma once

#include <torchfea.h>

namespace torchfea::cpp
{
    /// Public static solver settings, initialized to the C API defaults.
    struct StaticOptions : torchfea_options_static
    {
        /// Initializes all solver settings from the public C API.
        StaticOptions();
    };

    /// Public contact search and penalty settings, initialized to contact defaults.
    struct ContactOptions : torchfea_options_contact
    {
        /// Initializes all settings for contact between two bodies.
        ContactOptions();
        /// Creates the distinct defaults for self-contact.
        ///
        /// @return Fully initialized self-contact settings.
        static ContactOptions self_contact();
    };
}  // namespace torchfea::cpp
