//! FEX `.asm` `%ifdef CONFIG` JSON parser, feature skip classifier, and
//! `xfail.txt` allowlist loader.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Guest execution mode specified by the FEX test config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TestMode {
    Bit64,
    Bit32,
}

/// Register key supported by FEX `RegData`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegKey {
    Rip,
    Gpr(u8),
    Xmm(u8),
    Mm(u8),
    Fs,
    Gs,
}

impl RegKey {
    pub fn parse(name: &str) -> Option<RegKey> {
        let u = name.trim().to_ascii_uppercase();
        Some(match u.as_str() {
            "RIP" => RegKey::Rip,
            "RAX" => RegKey::Gpr(0),
            "RCX" => RegKey::Gpr(1),
            "RDX" => RegKey::Gpr(2),
            "RBX" => RegKey::Gpr(3),
            "RSP" => RegKey::Gpr(4),
            "RBP" => RegKey::Gpr(5),
            "RSI" => RegKey::Gpr(6),
            "RDI" => RegKey::Gpr(7),
            "R8" => RegKey::Gpr(8),
            "R9" => RegKey::Gpr(9),
            "R10" => RegKey::Gpr(10),
            "R11" => RegKey::Gpr(11),
            "R12" => RegKey::Gpr(12),
            "R13" => RegKey::Gpr(13),
            "R14" => RegKey::Gpr(14),
            "R15" => RegKey::Gpr(15),
            "FS" => RegKey::Fs,
            "GS" => RegKey::Gs,
            _ => {
                if let Some(rest) = u.strip_prefix("XMM") {
                    let n: u8 = rest.parse().ok()?;
                    if n < 16 {
                        return Some(RegKey::Xmm(n));
                    }
                    return None;
                }
                if let Some(rest) = u.strip_prefix("MM") {
                    let n: u8 = rest.parse().ok()?;
                    if n < 8 {
                        return Some(RegKey::Mm(n));
                    }
                    return None;
                }
                return None;
            }
        })
    }

    pub fn display_name(self) -> String {
        const GPRS: [&str; 16] = [
            "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11",
            "R12", "R13", "R14", "R15",
        ];
        match self {
            RegKey::Rip => "RIP".to_string(),
            RegKey::Gpr(n) => GPRS[n as usize].to_string(),
            RegKey::Xmm(n) => format!("XMM{n}"),
            RegKey::Mm(n) => format!("MM{n}"),
            RegKey::Fs => "FS".to_string(),
            RegKey::Gs => "GS".to_string(),
        }
    }
}

/// Parsed `%ifdef CONFIG` metadata from one FEX `.asm` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestConfig {
    pub mode: TestMode,
    pub host_features: Vec<String>,
    pub stack_size: u64,
    pub entry_point: u64,
    pub memory_regions: BTreeMap<u64, u64>,
    pub memory_data: BTreeMap<u64, Vec<u8>>,
    pub reg_data: BTreeMap<RegKey, Vec<u64>>,
    pub env: BTreeMap<String, String>,
    pub x87_reduced_precision: bool,
}

impl Default for TestConfig {
    fn default() -> Self {
        Self {
            mode: TestMode::Bit64,
            host_features: Vec::new(),
            stack_size: 4096,
            entry_point: 1,
            memory_regions: BTreeMap::new(),
            memory_data: BTreeMap::new(),
            reg_data: BTreeMap::new(),
            env: BTreeMap::new(),
            x87_reduced_precision: false,
        }
    }
}

/// Parse an integer string the way Python `int(s, 0)` does (supporting `0x`,
/// `0b`, `0o`, decimal, underscores, and leading `-`).
pub fn parse_int_u64(raw: &str) -> Result<u64, String> {
    let s = raw.trim().replace('_', "");
    if let Some(neg) = s.strip_prefix('-') {
        let mag = parse_unsigned(neg)?;
        return Ok(mag.wrapping_neg());
    }
    parse_unsigned(&s)
}

fn parse_unsigned(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("bad hex '{s}': {e}"))
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2).map_err(|e| format!("bad bin '{s}': {e}"))
    } else if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        u64::from_str_radix(oct, 8).map_err(|e| format!("bad oct '{s}': {e}"))
    } else {
        s.parse::<u64>().map_err(|e| format!("bad int '{s}': {e}"))
    }
}

/// Exact port of FEX's `json_config_parse.py::parse_hexstring`:
/// each space-separated token is stripped of optional leading `0x` and parsed
/// from right to left in 2-nibble chunks (little-endian bytes).
pub fn parse_hexstring(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for tok in s.split(' ') {
        if tok.is_empty() {
            continue;
        }
        let mut num = tok
            .strip_prefix("0x")
            .or_else(|| tok.strip_prefix("0X"))
            .unwrap_or(tok);
        while !num.is_empty() {
            let split = num.len().saturating_sub(2);
            let byte_str = &num[split..];
            let b = u8::from_str_radix(byte_str, 16)
                .map_err(|e| format!("bad hex byte '{byte_str}' in '{s}': {e}"))?;
            out.push(b);
            num = &num[..split];
        }
    }
    Ok(out)
}

/// Extract and parse `%ifdef CONFIG ... %endif` from a FEX `.asm` source text.
pub fn parse_asm_config(asm_text: &str) -> Result<TestConfig, String> {
    let Some((_, rest)) = asm_text.split_once("%ifdef CONFIG") else {
        return Ok(TestConfig::default());
    };
    let Some((json_part, _)) = rest.split_once("%endif") else {
        return Err("missing %endif after %ifdef CONFIG".into());
    };
    let val: serde_json::Value =
        serde_json::from_str(json_part.trim()).map_err(|e| format!("invalid CONFIG JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "CONFIG JSON must be an object".to_string())?;

    let mut cfg = TestConfig::default();
    for (k, v) in obj {
        match k.to_ascii_uppercase().as_str() {
            "MODE" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "Mode must be a string".to_string())?;
                cfg.mode = match s.to_ascii_uppercase().as_str() {
                    "32BIT" => TestMode::Bit32,
                    "64BIT" => TestMode::Bit64,
                    other => return Err(format!("unknown Mode '{other}'")),
                };
            }
            "HOSTFEATURES" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "HostFeatures must be an array".to_string())?;
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| "HostFeatures entry must be a string".to_string())?;
                    cfg.host_features.push(s.to_ascii_uppercase());
                }
            }
            "STACKSIZE" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "StackSize must be a string".to_string())?;
                cfg.stack_size = parse_int_u64(s)?;
            }
            "ENTRYPOINT" => {
                let s = v
                    .as_str()
                    .ok_or_else(|| "EntryPoint must be a string".to_string())?;
                cfg.entry_point = parse_int_u64(s)?;
            }
            "MEMORYREGIONS" => {
                let map = v
                    .as_object()
                    .ok_or_else(|| "MemoryRegions must be an object".to_string())?;
                for (addr_s, size_v) in map {
                    let addr = parse_int_u64(addr_s)?;
                    let size_s = size_v
                        .as_str()
                        .ok_or_else(|| "MemoryRegions size must be a string".to_string())?;
                    let size = parse_int_u64(size_s)?;
                    cfg.memory_regions.insert(addr, size);
                }
            }
            "MEMORYDATA" => {
                let map = v
                    .as_object()
                    .ok_or_else(|| "MemoryData must be an object".to_string())?;
                for (addr_s, data_v) in map {
                    let addr = parse_int_u64(addr_s)?;
                    let data_s = data_v
                        .as_str()
                        .ok_or_else(|| "MemoryData value must be a string".to_string())?;
                    cfg.memory_data.insert(addr, parse_hexstring(data_s)?);
                }
            }
            "REGDATA" => {
                let map = v
                    .as_object()
                    .ok_or_else(|| "RegData must be an object".to_string())?;
                for (reg_s, val_v) in map {
                    let rk = RegKey::parse(reg_s)
                        .ok_or_else(|| format!("unknown RegData key '{reg_s}'"))?;
                    let mut words = Vec::new();
                    if let Some(arr) = val_v.as_array() {
                        for item in arr {
                            let s = item
                                .as_str()
                                .ok_or_else(|| "RegData array item must be string".to_string())?;
                            words.push(parse_int_u64(s)?);
                        }
                    } else if let Some(s) = val_v.as_str() {
                        words.push(parse_int_u64(s)?);
                    } else {
                        return Err(format!("RegData '{reg_s}' must be string or array"));
                    }
                    cfg.reg_data.insert(rk, words);
                }
            }
            "ENV" => {
                let map = v
                    .as_object()
                    .ok_or_else(|| "Env must be an object".to_string())?;
                for (ek, ev) in map {
                    let es = ev
                        .as_str()
                        .ok_or_else(|| "Env value must be string".to_string())?;
                    if ek.eq_ignore_ascii_case("FEX_X87REDUCEDPRECISION") && es == "1" {
                        cfg.x87_reduced_precision = true;
                    }
                    cfg.env.insert(ek.clone(), es.to_string());
                }
            }
            "X87REDUCEDPRECISION" | "X86REDUCEDPRECISION" => {
                if v.as_bool() == Some(true) || v.as_str() == Some("1") {
                    cfg.x87_reduced_precision = true;
                }
            }
            "MATCH" | "IGNORE" | "ABI" => {}
            _ => {}
        }
    }
    Ok(cfg)
}

/// Reason a test is cleanly skipped because it tests an ISA extension or OS
/// facility outside Armor's scope (never used to hide real Armor bugs).
pub fn skip_reason(cfg: &TestConfig, rel_path: &str) -> Option<&'static str> {
    // Check declared HostFeatures first.
    for f in &cfg.host_features {
        match f.as_str() {
            "3DNOW" => return Some("unsupported-ext:3DNow"),
            "SSE4A" => return Some("unsupported-ext:SSE4a"),
            "EMMI" => return Some("unsupported-ext:EMMI"),
            "LINUX" => return Some("unsupported-os:Linux-syscall"),
            "AVX_VNNI" => return Some("unsupported-ext:AVX_VNNI"),
            "AVX_NE_CONVERT" => return Some("unsupported-ext:AVX_NE_CONVERT"),
            "AVX_IFMA" => return Some("unsupported-ext:AVX_IFMA"),
            "AVX_VNNI_INT8" => return Some("unsupported-ext:AVX_VNNI_INT8"),
            "AVX_VNNI_INT16" => return Some("unsupported-ext:AVX_VNNI_INT16"),
            "SHA512" => return Some("unsupported-ext:SHA512"),
            "CLZERO" => return Some("unsupported-ext:CLZERO"),
            "SERIALIZE" => return Some("unsupported-ext:SERIALIZE"),
            "FSGSBASE" => return Some("unsupported-ext:FSGSBASE"),
            "RAND" => return Some("unsupported-ext:RDRAND/RDSEED"),
            "CLWB" => return Some("unsupported-ext:CLWB"),
            "RDPID" => return Some("unsupported-ext:RDPID"),
            _ => {}
        }
    }

    // Untagged tests in FEX that require unsupported CPU extensions or OS syscalls,
    // plus FEX's own universally disabled / host-incompatible tests.
    match rel_path {
        // Untagged 3DNow! (in FEX Disabled_Tests_host: "# 3DNow!")
        "ASM/modrm_oob/DDD.asm" => Some("unsupported-ext:3DNow"),
        // Untagged FSGSBASE (execute rdfsbase/rdgsbase/wrfsbase/wrgsbase directly)
        "ASM/Secondary/15_F3_00.asm"
        | "ASM/Secondary/15_F3_01.asm"
        | "ASM/Secondary/15_F3_02.asm"
        | "ASM/Secondary/15_F3_02_2.asm"
        | "ASM/Secondary/15_F3_03.asm"
        | "ASM/Secondary/15_F3_03_2.asm"
        | "ASM/FEX_bugs/o16_segmentpushpop.asm"
        | "ASM/FEX_bugs/tls_vector_element.asm"
        | "ASM/Primary/Primary_D7.asm" => Some("unsupported-ext:FSGSBASE"),
        // Untagged Linux kernel syscalls (int 0x80 / syscall)
        "32Bit_ASM/FEX_bugs/InlineSyscall.asm"
        | "ASM/FEX_bugs/32bit_syscall.asm"
        | "ASM/TwoByte/0F_02.asm" => Some("unsupported-os:Linux-syscall"),
        // FEX Disabled_Tests / Disabled_Tests_host (untestable, benchmark, FEX-only thunk/quirk, UB)
        "ASM/Primary/Primary_E8.asm" | "ASM/Primary/Primary_E9.asm" => {
            Some("fex-disabled:untestable-far-jmp")
        }
        "ASM/FEX_bugs/XeSS_quadratic.asm" => Some("fex-disabled:benchmark"),
        "ASM/TwoByte/0F_3F.asm" => Some("fex-disabled:fex-thunk-opcode"),
        // FEX Disabled_Tests_host: expects FEX's partial MXCSR 0xFFC0; real x86-64 and Armor return 0xFFFF.
        "ASM/VEX/vldmxcsr.asm" => Some("fex-disabled:host-incompatible-mxcsr"),
        // FEX 32Bit_ASM/Disabled_Tests: expects hardcoded Linux LDT selector 0x50.
        "32Bit_ASM/Secondary/06_XX_00.asm" => Some("fex-disabled:hardcoded-ldt-selector"),
        // FEX Disabled_Tests on all architectures ("Relies on undefined behaviour / rounding correctness").
        "ASM/X87/D9_F2.asm"
        | "ASM/X87/D9_F8.asm"
        | "ASM/X87/D9_F9.asm"
        | "32Bit_ASM/X87/D9_F2.asm"
        | "32Bit_ASM/X87/D9_F8.asm"
        | "32Bit_ASM/X87/D9_F9.asm" => Some("fex-disabled:x87-ub-or-rounding"),
        _ => None,
    }
}

/// Exact register delta for a documented x87 precision limitation.
#[derive(Clone, Debug)]
pub struct XfailEntry {
    pub reason: String,
    pub signature: String,
}

#[derive(Clone, Debug, Default)]
pub struct XfailList {
    pub entries: BTreeMap<String, XfailEntry>,
}

impl XfailList {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("reading xfail file {}: {e}", path.display()))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut entries = BTreeMap::new();
        for (idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (path_part, reason) = match line.split_once('#') {
                Some((p, r)) => (p.trim(), r.trim()),
                None => {
                    return Err(format!(
                        "xfail line {}: missing '# <reason>' for '{line}'",
                        idx + 1
                    ));
                }
            };
            let Some((reason, signature)) = reason.split_once('|') else {
                return Err(format!(
                    "xfail line {}: missing register signature",
                    idx + 1
                ));
            };
            let reason = reason.trim();
            let signature = signature.trim();
            if path_part.is_empty()
                || signature.is_empty()
                || !reason
                    .strip_prefix("design:x87-f64-precision:")
                    .is_some_and(|cause| !cause.trim().is_empty())
            {
                return Err(format!(
                    "xfail line {}: expected path, x87 precision reason and register signature",
                    idx + 1
                ));
            }
            let entry = XfailEntry {
                reason: reason.into(),
                signature: signature.into(),
            };
            if entries.insert(path_part.to_string(), entry).is_some() {
                return Err(format!(
                    "xfail line {}: duplicate entry '{path_part}'",
                    idx + 1
                ));
            }
        }
        Ok(Self { entries })
    }

    pub fn reason(&self, rel_path: &str) -> Option<&str> {
        self.entries
            .get(rel_path)
            .map(|entry| entry.reason.as_str())
    }
}

/// Discover all `.asm` files under `<fex_unittests>/ASM` and `<fex_unittests>/32Bit_ASM`.
pub fn discover_tests(fex_unittests: &Path) -> Result<Vec<String>, String> {
    let mut out = BTreeSet::new();
    for sub in ["ASM", "32Bit_ASM"] {
        let root = fex_unittests.join(sub);
        if !root.is_dir() {
            return Err(format!("missing FEX test directory: {}", root.display()));
        }
        walk_asm(&root, fex_unittests, &mut out)?;
    }
    Ok(out.into_iter().collect())
}

fn walk_asm(dir: &Path, base: &Path, out: &mut BTreeSet<String>) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            walk_asm(&path, base, out)?;
        } else if path.extension().and_then(|e| e.to_str()) == Some("asm") {
            let rel = path
                .strip_prefix(base)
                .map_err(|e| format!("strip_prefix: {e}"))?
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hexstring_matches_fex_python() {
        assert_eq!(
            parse_hexstring("AA BB CC DD").unwrap(),
            [0xAA, 0xBB, 0xCC, 0xDD]
        );
        assert_eq!(
            parse_hexstring("00000001 00000000").unwrap(),
            [1, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            parse_hexstring("0x123456789").unwrap(),
            [0x89, 0x67, 0x45, 0x23, 0x01]
        );
        assert_eq!(
            parse_hexstring("0xdeadbeef").unwrap(),
            [0xef, 0xbe, 0xad, 0xde]
        );
    }

    #[test]
    fn parse_config_64_and_32() {
        let asm = r#"
%ifdef CONFIG
{
  "Mode": "32BIT",
  "HostFeatures": ["AVX", "BMI1"],
  "RegData": {
    "RAX": "0xFFFF_0003",
    "XMM0": ["0x1", "0x2", "0x3", "0x4"],
    "MM7": ["0xc000000000000000", "0x4000"]
  },
  "MemoryRegions": { "0x10000000": "4096" },
  "MemoryData": { "0x10000000": "AA BB CC DD" }
}
%endif
hlt
"#;
        let cfg = parse_asm_config(asm).unwrap();
        assert_eq!(cfg.mode, TestMode::Bit32);
        assert_eq!(cfg.host_features, vec!["AVX", "BMI1"]);
        assert_eq!(cfg.reg_data[&RegKey::Gpr(0)], vec![0xFFFF_0003]);
        assert_eq!(cfg.reg_data[&RegKey::Xmm(0)], vec![1, 2, 3, 4]);
        assert_eq!(
            cfg.reg_data[&RegKey::Mm(7)],
            vec![0xc000_0000_0000_0000, 0x4000]
        );
        assert_eq!(cfg.memory_regions[&0x1000_0000], 4096);
        assert_eq!(cfg.memory_data[&0x1000_0000], vec![0xAA, 0xBB, 0xCC, 0xDD]);
        assert_eq!(skip_reason(&cfg, "32Bit_ASM/foo.asm"), None);
    }

    #[test]
    fn skip_unsupported_extensions() {
        let mut cfg = TestConfig::default();
        cfg.host_features.push("3DNOW".into());
        assert_eq!(
            skip_reason(&cfg, "ASM/3DNow/foo.asm"),
            Some("unsupported-ext:3DNow")
        );
        cfg.host_features = vec!["AVX_VNNI".into()];
        assert_eq!(
            skip_reason(&cfg, "ASM/VEX/vnni.asm"),
            Some("unsupported-ext:AVX_VNNI")
        );
        cfg.host_features = vec!["AVX".into(), "AES256".into()];
        assert_eq!(skip_reason(&cfg, "ASM/VEX/vaes.asm"), None);
    }

    #[test]
    fn xfail_requires_reason() {
        let line = "ASM/foo.asm # design:x87-f64-precision: rounded | MM0.f80=10^1";
        let xf = XfailList::parse(line).unwrap();
        assert_eq!(
            xf.reason("ASM/foo.asm"),
            Some("design:x87-f64-precision: rounded")
        );
        assert!(XfailList::parse("ASM/foo.asm").is_err());
        assert!(XfailList::parse("ASM/foo.asm # design:x87-f64-precision: rounded").is_err());
        assert!(
            XfailList::parse("ASM/foo.asm # design:x87-f64-precision: | MM0.f80=10^1").is_err()
        );
        assert!(XfailList::parse("ASM/foo.asm # timeout | MM0.f80=10^1").is_err());
        assert!(XfailList::parse(&format!("{line}\n{line}")).is_err());
    }
}
