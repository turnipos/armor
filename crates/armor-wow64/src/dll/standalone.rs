//! The build without the `proxy` feature (`build.sh --standalone`): no FEX string, import or
//! fallback. `BTCpuProcessInit` either brings Armor up or ends the process, so once it returns
//! every export takes its `sim::active()` branch and `forward!` keeps only the arm Wine's
//! own stubs use for a missing export (never reached in practice).

/// `forward!` without a target: use the arguments (they are live in the other branch) and
/// evaluate `$absent`.
macro_rules! forward {
    ($name:literal, $ty:ty, ($($a:expr),*), $absent:expr) => {{
        let _ = ($($a,)*);
        $absent
    }};
}
pub(crate) use forward;
