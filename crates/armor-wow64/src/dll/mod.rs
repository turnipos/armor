//! The DLL proper (Windows on ARM64 only): exports, the FEX proxy (feature
//! `proxy`, else `standalone`), `Wow64Host`, the private heap and the simulator.

mod api;
mod diskio;
mod heap;
mod host;
mod nt;
#[cfg(feature = "proxy")]
mod proxy;
mod rt;
mod sim;
#[cfg(not(feature = "proxy"))]
mod standalone;
