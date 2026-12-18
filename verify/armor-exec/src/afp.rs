//! Match the macOS oracle's lowering to the FP environment the runtime can install.
//! Keep this independent of macOS so Linux ARM64 can exercise both host profiles.

use armor_core::Features;
use armor_runtime::HostFeatures;

pub(crate) fn for_host(mut requested: Features, host: HostFeatures) -> Features {
    requested.afp &= host.afp;
    requested.rpres &= requested.afp && host.rpres;
    requested
}
