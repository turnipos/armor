//! Wine's WoW64 CPU interface: the names `wow64.dll` looks up with
//! `RtlFindExportedRoutineByName` (`dlls/wow64/syscall.c:1014-1041`,
//! f62d10f7) plus `BTCpuSuspendLocalThread` (exported by FEX's
//! `libwow64fex.def`, not looked up by that Wine). Every one is a real
//! function export: Wine's lookup returns NULL for PE forwarders.

/// Every export of `libwow64armor.dll`, in `libwow64armor.def` order.
pub const EXPORTS: [&str; 24] = [
    "BTCpuFlushInstructionCache2",
    "BTCpuFlushInstructionCacheHeavy",
    "BTCpuGetBopCode",
    "BTCpuGetContext",
    "BTCpuIsProcessorFeaturePresent",
    "BTCpuNotifyMapViewOfSection",
    "BTCpuNotifyMemoryAlloc",
    "BTCpuNotifyMemoryDirty",
    "BTCpuNotifyMemoryFree",
    "BTCpuNotifyMemoryProtect",
    "BTCpuNotifyMemoryWrite",
    "BTCpuNotifyProcessExecuteFlagsChange",
    "BTCpuNotifyReadFile",
    "BTCpuNotifyUnmapViewOfSection",
    "BTCpuProcessInit",
    "BTCpuProcessTerm",
    "BTCpuResetToConsistentState",
    "BTCpuSetContext",
    "BTCpuSimulate",
    "BTCpuSuspendLocalThread",
    "BTCpuThreadInit",
    "BTCpuThreadTerm",
    "BTCpuUpdateProcessorInformation",
    "__wine_get_unix_opcode",
];

/// Exports Wine can't run without (it calls them unconditionally).
pub const REQUIRED: [&str; 6] = [
    "BTCpuGetBopCode",
    "BTCpuProcessInit",
    "BTCpuSimulate",
    "BTCpuGetContext",
    "BTCpuSetContext",
    "__wine_get_unix_opcode",
];

/// Index of `name` in [`EXPORTS`].
pub const fn index(name: &str) -> usize {
    let n = name.as_bytes();
    let mut i = 0;
    while i < EXPORTS.len() {
        let e = EXPORTS[i].as_bytes();
        if e.len() == n.len() {
            let mut j = 0;
            while j < n.len() && e[j] == n[j] {
                j += 1;
            }
            if j == n.len() {
                return i;
            }
        }
        i += 1;
    }
    panic!("not an export")
}

/// The `.def` file `build.sh` links with.
pub const DEF: &str = include_str!("../libwow64armor.def");

/// Export names listed in a `.def` file's `EXPORTS` section.
pub fn def_names(def: &str) -> impl Iterator<Item = &str> {
    def.lines()
        .skip_while(|l| l.trim() != "EXPORTS")
        .skip(1)
        .map(|l| l.split(';').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .map(|l| l.split_whitespace().next().unwrap_or(""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn def_file_lists_exactly_the_interface() {
        let def: alloc::vec::Vec<&str> = def_names(DEF).collect();
        assert_eq!(
            def, EXPORTS,
            "libwow64armor.def must match EXPORTS (order too)"
        );
        assert!(DEF.lines().any(|l| l.trim() == "LIBRARY libwow64armor.dll"));
        let mut sorted = EXPORTS;
        sorted.sort_unstable();
        assert_eq!(sorted, EXPORTS, "sorted, like the PE name table");
        for r in REQUIRED {
            assert!(EXPORTS.contains(&r));
        }
        assert_eq!(index("BTCpuSimulate"), 18);
        assert_eq!(index("__wine_get_unix_opcode"), 23);
    }
}
