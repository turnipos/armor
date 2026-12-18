//! Verifies `libwow64armor.dll` as Wine's WoW64 CPU DLL:
//! `cargo run --example pecheck -- out/libwow64armor.dll [out/libwow64armor.map]`.
//! Exit status 1 on any problem.

use libwow64armor::exports::EXPORTS;
use libwow64armor::pe::{check_wow64_dll, count_bytes, parse};

fn main() {
    let mut args = std::env::args().skip(1);
    let dll = args.next().expect("usage: pecheck <dll> [map]");
    let map = args.next();
    let bytes = std::fs::read(&dll).expect("read dll");
    let info = match parse(&bytes) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("pecheck: {dll}: {e}");
            std::process::exit(1);
        }
    };
    let mut bad = check_wow64_dll(&info, &EXPORTS, &["ntdll.dll", "wow64.dll"]);
    if !info.dll_name.eq_ignore_ascii_case("libwow64armor.dll") {
        bad.push(format!(
            "export directory names {}, want libwow64armor.dll",
            info.dll_name
        ));
    }
    let chkstk_in_file = count_bytes(&bytes, b"__chkstk");
    if chkstk_in_file != 0 {
        bad.push(format!("{chkstk_in_file} __chkstk name(s) in the file"));
    }
    let chkstk_in_map = map.as_ref().map(|m| {
        let text = std::fs::read_to_string(m).expect("read map");
        text.lines().filter(|l| l.contains("chkstk")).count()
    });
    if let Some(n) = chkstk_in_map
        && n != 0
    {
        bad.push(format!("{n} __chkstk symbol(s) in the link map"));
    }

    println!("file:      {dll} ({} bytes)", bytes.len());
    println!(
        "machine:   {:#06x} (IMAGE_FILE_MACHINE_ARM64 = 0xaa64)",
        info.machine
    );
    println!("dll name:  {}", info.dll_name);
    println!(
        "builtin:   {} (Wine builtin marker at 0x40)",
        if info.wine_builtin { "YES" } else { "no" }
    );
    println!("entry:     {:#x}", info.entry_rva);
    let secs: Vec<String> = info
        .sections
        .iter()
        .map(|s| format!("{}({:#x})", s.name, s.vsize))
        .collect();
    println!("sections:  {}", secs.join(" "));
    println!(
        "exports:   {} (want {}), forwarders {}",
        info.exports.len(),
        EXPORTS.len(),
        info.forwarders.len()
    );
    for e in &info.exports {
        println!("  {e}");
    }
    for i in &info.imports {
        println!(
            "imports:   {} ({}): {}",
            i.dll,
            i.names.len(),
            i.names.join(" ")
        );
    }
    println!(
        "__chkstk:  {} in file, {} in map",
        chkstk_in_file,
        chkstk_in_map.map_or("-".to_string(), |n| n.to_string())
    );
    if bad.is_empty() {
        println!("pecheck: OK");
    } else {
        for b in &bad {
            eprintln!("pecheck: FAIL {b}");
        }
        std::process::exit(1);
    }
}
