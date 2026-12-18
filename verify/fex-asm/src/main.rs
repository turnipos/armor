//! CLI for running FEX-Emu's public `.asm` test corpus on Armor.

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod cli {
    use fex_asm::config::{XfailList, discover_tests, parse_asm_config, skip_reason};
    use fex_asm::outcome::{FailKind, RunOutcome, Verdict};
    use fex_asm::runner::{FexRunner, host_has_afp};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;

    pub fn main() -> std::process::ExitCode {
        let mut fex_dir: Option<PathBuf> = None;
        let mut cache_dir: Option<PathBuf> = None;
        let mut xfail_path: Option<PathBuf> = None;
        let mut filter: Option<String> = None;
        let mut json_out: Option<PathBuf> = None;
        let mut verbose = false;
        let mut use_rpres = true;

        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--fex-dir" => fex_dir = args.next().map(PathBuf::from),
                "--cache-dir" => cache_dir = args.next().map(PathBuf::from),
                "--xfail" => xfail_path = args.next().map(PathBuf::from),
                "--filter" => filter = args.next(),
                "--json-out" => json_out = args.next().map(PathBuf::from),
                "--verbose" | "-v" => verbose = true,
                "--no-rpres" => use_rpres = false,
                "--help" | "-h" => {
                    eprintln!(
                        "Usage: fex-asm --fex-dir <fex/unittests> --cache-dir <dir> [--xfail <file>] [--filter <substr>] [--json-out <file>] [--no-rpres] [-v]"
                    );
                    return std::process::ExitCode::SUCCESS;
                }
                other => {
                    eprintln!("unknown argument: {other}");
                    return std::process::ExitCode::FAILURE;
                }
            }
        }

        let (Some(fex_dir), Some(cache_dir)) = (fex_dir, cache_dir) else {
            eprintln!("error: --fex-dir and --cache-dir are required");
            return std::process::ExitCode::FAILURE;
        };

        let xfails = match xfail_path {
            Some(ref p) => match XfailList::load(p) {
                Ok(x) => x,
                Err(e) => {
                    eprintln!("error: {e}");
                    return std::process::ExitCode::FAILURE;
                }
            },
            None => XfailList::default(),
        };

        let tests = match discover_tests(&fex_dir) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };

        let host_afp = host_has_afp();
        let mut runner = match FexRunner::new(use_rpres) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error initializing Armor runner: {e}");
                return std::process::ExitCode::FAILURE;
            }
        };

        let start = Instant::now();
        let mut total = 0usize;
        let mut assembled = 0usize;
        let mut passed = 0usize;
        let mut xfailed = 0usize;
        let mut xpassed: Vec<(String, String)> = Vec::new();
        let mut unexpected_fails: Vec<(String, FailKind, String)> = Vec::new();
        let mut skip_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut fail_kind_counts: BTreeMap<FailKind, usize> = BTreeMap::new();
        let mut json_records: Vec<serde_json::Value> = Vec::new();

        for rel in &tests {
            if let Some(ref flt) = filter
                && !rel.contains(flt.as_str())
            {
                continue;
            }
            total += 1;

            let mut run = || -> Result<Option<RunOutcome>, String> {
                let asm_text = std::fs::read_to_string(fex_dir.join(rel))
                    .map_err(|e| format!("read asm: {e}"))?;
                let cfg = parse_asm_config(&asm_text).map_err(|e| format!("parse config: {e}"))?;
                let host_reason = (!host_afp && cfg.host_features.iter().any(|f| f == "AFP"))
                    .then_some("host-missing:AFP");
                if let Some(reason) = skip_reason(&cfg, rel).or(host_reason) {
                    *skip_counts.entry(reason.to_string()).or_default() += 1;
                    if verbose {
                        println!("SKIP  {rel}  ({reason})");
                    }
                    return Ok(None);
                }

                let bin_path = cache_dir.join(format!("{rel}.bin"));
                let code = std::fs::read(&bin_path)
                    .map_err(|e| format!("missing assembled binary {}: {e}", bin_path.display()))?;
                assembled += 1;
                Ok(Some(runner.run_test(&cfg, &code)))
            };
            let outcome = match run() {
                Ok(Some(outcome)) => outcome,
                Ok(None) => continue,
                Err(detail) => RunOutcome::Fail {
                    kind: FailKind::Harness,
                    detail,
                },
            };

            match xfails.classify(rel, outcome) {
                Verdict::Pass => {
                    passed += 1;
                    if verbose {
                        println!("PASS  {rel}");
                    }
                }
                Verdict::Xpass(r) => {
                    xpassed.push((rel.clone(), r.to_string()));
                    println!("XPASS {rel}  (was xfail: {r})");
                }
                Verdict::Failure {
                    kind,
                    detail,
                    xfail,
                } => {
                    *fail_kind_counts.entry(kind).or_default() += 1;
                    if json_out.is_some() {
                        json_records.push(serde_json::json!({
                            "test": rel,
                            "kind": kind.as_str(),
                            "detail": detail,
                            "xfail": xfail,
                        }));
                    }
                    if let Some(r) = xfail {
                        xfailed += 1;
                        if verbose {
                            println!("XFAIL {rel}  [{r}] ({}: {detail})", kind.as_str());
                        }
                    } else {
                        println!("FAIL  {rel}  ({}: {detail})", kind.as_str());
                        if let Some(entry) = xfails.entries.get(rel) {
                            println!("      expected reg-mismatch: {}", entry.signature);
                        }
                        unexpected_fails.push((rel.clone(), kind, detail));
                    }
                }
            }
        }

        let elapsed = start.elapsed();
        let skipped: usize = skip_counts.values().sum();

        if let Some(ref out) = json_out {
            let report = serde_json::json!({
                "total": total,
                "assembled": assembled,
                "passed": passed,
                "xfailed": xfailed,
                "xpassed": xpassed.len(),
                "failed": unexpected_fails.len(),
                "skipped": skipped,
                "skip_by_reason": skip_counts,
                "elapsed_ms": elapsed.as_millis(),
                "failures": json_records,
            });
            if let Ok(s) = serde_json::to_string_pretty(&report) {
                let _ = std::fs::write(out, s);
            }
        }

        println!(
            "\n=== FEX ASM Corpus Summary ({:.2}s) ===",
            elapsed.as_secs_f64()
        );
        println!(
            "total={total}  ran={assembled}  pass={passed}  xfail={xfailed}  xpass={}  fail={}  skip={skipped}",
            xpassed.len(),
            unexpected_fails.len()
        );
        if !skip_counts.is_empty() {
            println!("Skips by reason:");
            for (r, c) in &skip_counts {
                println!("  {c:4}  {r}");
            }
        }
        if !fail_kind_counts.is_empty() {
            println!("All failures (fail+xfail) by kind:");
            for (k, c) in &fail_kind_counts {
                println!("  {c:4}  {}", k.as_str());
            }
        }

        if unexpected_fails.is_empty() && xpassed.is_empty() {
            std::process::ExitCode::SUCCESS
        } else {
            if !unexpected_fails.is_empty() {
                eprintln!(
                    "ERROR: {} unexpected failure(s) (no matching xfail signature)",
                    unexpected_fails.len()
                );
            }
            if !xpassed.is_empty() {
                eprintln!(
                    "ERROR: {} unexpected pass(es) (stale entries in xfail.txt — remove them!)",
                    xpassed.len()
                );
            }
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
mod cli {
    pub fn main() -> std::process::ExitCode {
        eprintln!(
            "fex-asm executes guest tests at 1:1 Linux virtual addresses (0x10000..0x5_0000_0000)."
        );
        eprintln!("Run it from macOS via: verify/fex-asm/run.sh");
        std::process::ExitCode::FAILURE
    }
}

fn main() -> std::process::ExitCode {
    cli::main()
}
