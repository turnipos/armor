#!/usr/bin/env python3
"""Schedule paired Wine runs; validate a capture before reporting any times.

Offline only. Never executes commands from the manifest or probes a PID.
See docs/MATCHED-BENCHMARKS.md for the collector contract and limitations.
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from statistics import median

ENGINES = {"armor": "standalone", "fex": "direct"}
FRONTENDS = {"i386": "wow64", "x64": "arm64ec"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def keys(obj, fields):
    require(type(obj) is dict and set(obj) == set(fields.split()), f"expected fields: {fields}")


def labels(obj, fields):
    for key in fields.split():
        value = obj[key]
        require(isinstance(value, str) and value.strip().lower() not in ("", "unknown", "todo", "tbd"),
                f"missing {key}")


def digest(value, size=64):
    require(isinstance(value, str) and re.fullmatch(f"[a-f0-9]{{{size}}}", value)
            and len(set(value)) > 1, f"expected a full {size}-digit hex pin, got {value!r}")


def validate_plan(plan):
    keys(plan, "session track pairs host engines cases")
    labels(plan, "session")
    require(plan["track"] in ("defaults", "matched"), "unknown track")
    n = plan["pairs"]
    require(type(n) is int and n >= 10 and not n % 2, "need an even number of pairs >= 10")
    host = plan["host"]
    keys(host, "arch machine os_kernel cpu_policy cooling graphics wine_sha256 rootfs_sha256")
    require(host["arch"] == "aarch64", "expected an ARM64 target")
    labels(host, "machine os_kernel cpu_policy cooling graphics")
    digest(host["wine_sha256"])
    digest(host["rootfs_sha256"])

    builds = plan["engines"]
    keys(builds, "armor fex")
    pins = set()
    for engine, mode in ENGINES.items():
        build = builds[engine]
        keys(build, "source revision recipe mode dll_sha256 effective")
        labels(build, "source recipe")
        digest(build["revision"], 40)
        require(build["mode"] == mode, f"expected {engine} {mode}")
        keys(build["dll_sha256"], "i386 x64")
        keys(build["effective"], "i386 x64")
        for arch in FRONTENDS:
            sha = build["dll_sha256"][arch]
            digest(sha)
            require(sha not in pins, "reused DLL digest")
            pins.add(sha)
            effective = build["effective"][arch]
            keys(effective, "x87 afp avx tso stack vector rep loops")
            labels(effective, "x87 afp avx tso stack vector rep loops")
            require(effective["x87"] == "f64" or (engine == "fex" and effective["x87"] == "f80"),
                    f"{engine}: unsupported x87 precision")
            for key in ("afp", "avx", "loops"):
                require(effective[key] in ("on", "off"), f"invalid {key} setting")
            for key in ("stack", "vector", "rep"):
                require(effective[key] in ("ordered", "relaxed"), f"invalid {key} setting")
    require(builds["armor"]["revision"] != builds["fex"]["revision"], "pin independent revisions")
    if plan["track"] == "matched":
        require(builds["armor"]["effective"] == builds["fex"]["effective"],
                "different effective settings in matched track")

    require(type(plan["cases"]) is dict and plan["cases"], "empty workload set")
    for name, case in plan["cases"].items():
        require(name.strip(), "unnamed workload")
        keys(case, "work expected_sha256")
        digest(case["expected_sha256"])
        work = case["work"]
        keys(work, "command inputs_sha256 images cache scene_seconds cap_fps")
        labels(work, "command")
        digest(work["inputs_sha256"])
        keys(work["cache"], "translator shaders os")
        labels(work["cache"], "translator shaders os")
        require(type(work["images"]) is dict and "guest" in work["images"], "missing guest")
        for image in work["images"].values():
            keys(image, "exe arch sha256")
            labels(image, "exe")
            require(image["arch"] in FRONTENDS, "unknown guest architecture")
            digest(image["sha256"])
        for arch in FRONTENDS:
            if name.endswith("-" + arch):
                require(work["images"]["guest"]["arch"] == arch, f"{name}: wrong bitness")
        seconds, cap = work["scene_seconds"], work["cap_fps"]
        require(type(seconds) is int and (seconds == 0 or seconds >= 120), "scene too short")
        require(type(cap) is int and cap >= 0 and (seconds or not cap), "invalid frame cap")


def schedule(plan, raw_plan):
    # Stable for the exact preregistered bytes; a new session changes the order.
    seed = hashlib.sha256(raw_plan).hexdigest()
    for name in plan["cases"]:
        pairs = range(1, plan["pairs"] + 1)
        order = sorted(pairs, key=lambda i: hashlib.sha256(f"{seed}:{name}:{i}".encode()).digest())
        armor_first = set(order[:len(order) // 2])
        for pair in pairs:
            engines = ("armor", "fex") if pair in armor_first else ("fex", "armor")
            for engine in engines:
                run_id = hashlib.sha256(f"{seed}:{name}:{pair}:{engine}".encode()).hexdigest()
                yield {"id": run_id, "case": name, "pair": pair, "engine": engine}


def check_processes(processes, images, engine, build):
    require(type(processes) is dict and set(processes) == set(images),
            "missing or extra process role")
    pids = set()
    for role, proc in processes.items():
        keys(proc, "pid mode modules entries fallback effective")
        pid = proc["pid"]
        require(type(pid) is int and pid > 0 and pid not in pids, "invalid or repeated PID")
        pids.add(pid)
        arch = images[role]["arch"]
        module = f"lib{FRONTENDS[arch]}{engine}.dll"
        require(proc["modules"] == {module: build["dll_sha256"][arch]},
                f"{role}: unexpected translator modules or DLL hash")
        require(proc["mode"] == build["mode"] and proc["fallback"] is False,
                f"{role}: proxy or fallback")
        require(type(proc["entries"]) is int and proc["entries"] > 0,
                f"{role}: no execution evidence")
        require(proc["effective"] == build["effective"][arch], f"{role}: settings drift")


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def frame_metrics(frames, seconds):
    require(type(frames) is list and len(frames) >= 100
            and all(type(us) is int and us > 0 for us in frames), "invalid frame intervals")
    total = sum(frames)
    require(total - frames[-1] < seconds * 1_000_000 <= total, "wrong scene duration")
    times = sorted(frames)
    n = len(times)
    tail = times[-((n + 99) // 100):]
    return {
        "fps": n * 1_000_000 / total,
        "low_1pct_fps": len(tail) * 1_000_000 / sum(tail),
        "p95_ms": times[(n * 95 + 99) // 100 - 1] / 1000,
        "p99_ms": times[(n * 99 + 99) // 100 - 1] / 1000,
    }


def check_run(plan, ticket, row, directory):
    require(row["ticket"] == ticket and type(row["ticket"]["pair"]) is int, "wrong run or order")
    require(row["status"] == "complete", f"attempt: {row['status']!r}")
    case = plan["cases"][ticket["case"]]
    work = case["work"]
    scene = work["scene_seconds"]
    fields = "ticket status exit_code timeout profiled host work processes capture_pid log_sha256 diagnostics "
    keys(row, fields + ("ready_ms frame_us visual_ok" if scene else "elapsed_ms"))
    require(type(row["exit_code"]) is int and row["exit_code"] == 0 and row["timeout"] is False,
            "guest failed or timed out")
    require(row["profiled"] is False, "profiled run")
    # JSON booleans and floating-point values compare equal to some integers in Python.
    require(row["host"] == plan["host"]
            and json.dumps(row["work"], sort_keys=True) == json.dumps(work, sort_keys=True),
            "host or workload drift")
    engine = ticket["engine"]
    check_processes(row["processes"], work["images"], engine, plan["engines"][engine])

    require(type(row["capture_pid"]) is int and row["capture_pid"] == row["processes"]["guest"]["pid"],
            "wrong capture PID")
    run_id = ticket["id"]
    log = (directory / f"{run_id}.log").read_bytes()
    prefix = (run_id + "\n").encode()
    require(log.startswith(prefix) and log[len(prefix):].strip()
            and hashlib.sha256(log).hexdigest() == row["log_sha256"], "empty, stale or changed log")
    output = (directory / f"{run_id}.output").read_bytes()
    require(output.strip() and hashlib.sha256(output).hexdigest() == case["expected_sha256"],
            "missing or incorrect output")

    diag = row["diagnostics"]
    if diag is not None:
        keys(diag, "compile_ms load_ms compile_scope")
        require(diag["compile_scope"] in ("includes_load", "excludes_load"), "unknown timer scope")
        for metric in ("compile_ms", "load_ms"):
            require(numeric(diag[metric]) and diag[metric] >= 0, f"invalid {metric}")
    # Counters can overlap and span threads. Never add them to elapsed or ready time.
    timer = "ready_ms" if scene else "elapsed_ms"
    require(numeric(row[timer]) and row[timer] > 0, f"invalid {timer}")
    result = {timer: row[timer]}
    if scene:
        require(row["visual_ok"] is True, "visual check failed")
        result.update(frame_metrics(row["frame_us"], scene))
    return result


def summarize(pairs):
    result = {}
    for metric in pairs[0]["armor"]:
        a = [pair["armor"][metric] for pair in pairs]
        f = [pair["fex"][metric] for pair in pairs]
        changes = [x - y for x, y in zip(a, f)]
        rng = random.Random(0)
        bootstrap = sorted(median(rng.choices(changes, k=len(changes))) for _ in range(2000))
        result[metric] = {
            "armor_median": median(a), "fex_median": median(f),
            "paired_armor_minus_fex": median(changes),
            "paired_range": [min(changes), max(changes)],
            "paired_bootstrap_95": [bootstrap[49], bootstrap[1949]],
        }
    return result


def check(plan, tickets, runs):
    by_case = {name: [{} for _ in range(plan["pairs"])] for name in plan["cases"]}
    with runs.open(encoding="utf-8") as src:
        for number, ticket in enumerate(tickets, 1):
            try:
                row = json.loads(next(src, ""), object_pairs_hook=unique_object)
                values = check_run(plan, ticket, row, runs.parent)
                by_case[ticket["case"]][ticket["pair"] - 1][ticket["engine"]] = values
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as err:
                raise ValueError(f"row {number} ({ticket['case']}/{ticket['engine']}): {err}") from err
        require(not src.readline(), "unexpected extra attempt")
    # Keep the pins and conditions attached to every exported summary.
    return {
        **plan,
        "cases": {name: {**plan["cases"][name], "metrics": summarize(pairs)}
                  for name, pairs in by_case.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("schedule", "check"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("runs", type=Path, nargs="?")
    args = parser.parse_args()
    if bool(args.runs) != (args.command == "check"):
        parser.error("only check requires a runs.jsonl file")
    try:
        raw = args.plan.read_bytes()
        plan = json.loads(raw, object_pairs_hook=unique_object)
        validate_plan(plan)
        tickets = schedule(plan, raw)
        if args.command == "schedule":
            for ticket in tickets:
                print(json.dumps(ticket))
        else:
            print(json.dumps(check(plan, tickets, args.runs), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as err:
        sys.exit(f"INCOMPLETE: {err}")


if __name__ == "__main__":
    main()
