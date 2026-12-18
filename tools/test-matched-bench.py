"""End-to-end checks using synthetic records only, no guest or emulator required."""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "matched-bench.py"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fixture():
    plan = json.loads((HERE / "matched-bench.example.json").read_text())
    plan["session"] = "synthetic-test"
    for key, value in plan["host"].items():
        if value is None:
            plan["host"][key] = sha(key) if key.endswith("sha256") else key
    for name, build in plan["engines"].items():
        build.update(source=name, revision=sha(name)[:40], recipe="fixture")
        for arch, settings in build["effective"].items():
            build["dll_sha256"][arch] = sha(name + arch)
            settings.update(x87="f64", afp="off", avx="off", tso="software", loops="on",
                            stack="ordered", vector="ordered", rep="ordered")
    for name, case in plan["cases"].items():
        case["expected_sha256"] = sha("result " + name)
        work = case["work"]
        work.update(command="fixture " + name, inputs_sha256=sha(name))
        guest = work["images"]["guest"]
        guest.update(exe=guest["exe"] or "game.exe", sha256=sha(name))
        if work["scene_seconds"]:
            work["images"]["launcher"] = {"exe": "start.exe", "arch": "x64", "sha256": sha("start")}
    return plan


def capture(folder, plan, ticket):
    case, engine = ticket["case"], ticket["engine"]
    work = plan["cases"][case]["work"]
    build = plan["engines"][engine]
    log = ticket["id"] + "\nfixture only\n"
    (folder / (ticket["id"] + ".log")).write_bytes(log.encode())
    (folder / (ticket["id"] + ".output")).write_bytes(("result " + case).encode())
    row = dict(ticket=ticket, status="complete", exit_code=0, timeout=False, profiled=False,
               host=plan["host"], work=work, processes={}, capture_pid=1, log_sha256=sha(log), diagnostics=None)
    for pid, (role, image) in enumerate(work["images"].items(), 1):
        arch = image["arch"]
        module = "lib" + ("wow64" if arch == "i386" else "arm64ec") + engine + ".dll"
        row["processes"][role] = dict(pid=pid, mode=build["mode"], fallback=False, entries=1,
                                      modules={module: build["dll_sha256"][arch]},
                                      effective=build["effective"][arch])
    if work["scene_seconds"]:
        row.update(ready_ms=123, visual_ok=True, frame_us=[50000] * 2300 + [100000] * 50)
    else:
        row["elapsed_ms"] = ticket["pair"] + (10 if engine == "armor" else 13)
        row["diagnostics"] = dict(compile_ms=6, load_ms=2, compile_scope="includes_load")
    return row


class Matched(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.plan = fixture()
        self.raw = json.dumps(self.plan)
        self.tickets = [json.loads(line) for line in self.cli(self.raw).splitlines()]
        self.rows = [capture(self.folder, self.plan, t) for t in self.tickets]

    def cli(self, raw, rows=None, ok=True):
        path = self.folder / "plan.json"
        path.write_text(raw)
        args = ["schedule", path]
        if rows is not None:
            runs = self.folder / "runs.jsonl"
            runs.write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = ["check", path, runs]
        result = subprocess.run([sys.executable, TOOL, *args], text=True, capture_output=True)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("INCOMPLETE", result.stderr)
            self.assertFalse(result.stdout)
        return result.stdout

    def test_schedule_and_summary(self):
        self.assertEqual(len({t["id"] for t in self.tickets}), 80)
        for case in self.plan["cases"]:
            starts = [t["engine"] for t in self.tickets[::2] if t["case"] == case]
            self.assertEqual(starts.count("armor"), 5)
        report = json.loads(self.cli(self.raw, self.rows))
        self.assertEqual(report["engines"], self.plan["engines"])
        cases = report["cases"]
        cpu = cases["lz4-i386"]["metrics"]["elapsed_ms"]
        self.assertEqual(cpu["armor_median"], 15.5)  # no compile or load time added
        self.assertEqual(cpu["paired_bootstrap_95"], [-3, -3])
        game = cases["game-route-i386"]["metrics"]
        self.assertEqual(game["p95_ms"]["armor_median"], 50)
        self.assertEqual(game["p99_ms"]["armor_median"], 100)
        self.assertEqual(game["low_1pct_fps"]["armor_median"], 10)

    def test_bad_plans(self):
        self.cli((HERE / "matched-bench.example.json").read_text(), ok=False)
        self.cli(self.raw.replace('{"session":', '{"session":"duplicate","session":'), ok=False)
        for change in ({"pairs": 4}, {"pairs": 11}):
            self.cli(json.dumps(self.plan | change), ok=False)
        fex = self.plan["engines"]["fex"]
        self.plan["engines"]["armor"]["effective"]["x64"]["x87"] = "f80"
        self.cli(json.dumps(self.plan), ok=False)
        self.plan["engines"]["armor"]["effective"]["x64"]["x87"] = "f64"
        fex["revision"] = "latest"
        self.cli(json.dumps(self.plan), ok=False)
        fex["revision"] = sha("fex")[:40]
        self.cli(json.dumps(self.plan | {"track": "matched"}))
        fex["effective"]["x64"]["avx"] = "on"
        self.cli(json.dumps(self.plan | {"track": "matched"}), ok=False)

    def test_ledger(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows[::-1],
                     [self.rows[0]] + self.rows[:-1]):
            self.cli(self.raw, rows, ok=False)
        self.cli(self.raw + "\n", self.rows, ok=False)
        run = self.tickets[0]["id"]
        (self.folder / (run + ".output")).write_bytes(b"wrong")
        self.cli(self.raw, self.rows, ok=False)
        capture(self.folder, self.plan, self.tickets[0])
        (self.folder / (run + ".log")).write_bytes(b"other run")
        self.cli(self.raw, self.rows, ok=False)

    def test_bad_capture(self):
        for field, value in (
            ("status", "skipped"), ("exit_code", 1), ("timeout", True), ("profiled", True),
            ("work.cap_fps", False), ("elapsed_ms", float("nan")), ("work.command", "other"), ("host.cpu_policy", "other"),
            ("processes.guest.mode", "proxy"), ("processes.guest.fallback", True),
            ("processes.guest.entries", 0), ("processes.guest.modules", {"other": sha("other")}),
            ("diagnostics.compile_scope", "unknown"), ("visual_ok", False), ("frame_us", [1] * 100),
            ("capture_pid", 2), ("processes.launcher.pid", 1), ("processes.launcher.effective.stack", "relaxed"),
        ):
            with self.subTest(field=field):
                rows = list(self.rows)
                index = -1 if field in ("visual_ok", "frame_us") or ".launcher." in field else 0
                obj = rows[index] = copy.deepcopy(rows[index])
                *path, key = field.split(".")
                for part in path:
                    obj = obj[part]
                obj[key] = value
                self.cli(self.raw, rows, ok=False)
        del self.rows[-1]["processes"]["launcher"]
        self.cli(self.raw, self.rows, ok=False)


if __name__ == "__main__":
    unittest.main()
