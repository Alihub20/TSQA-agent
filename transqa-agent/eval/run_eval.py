"""Evaluation: run each method against the BUGGY bank (to find bugs) and the
CLEAN bank (to count false alarms), then report the metrics from the proposal.

  python -m eval.run_eval                         # all methods, 1 run each
  python -m eval.run_eval --methods agent --runs 3
  python -m eval.run_eval --methods handwritten   # no API key needed

Methods: handwritten, single_prompt, agent, agent_no_reflection
Results: results/summary.md and results/summary.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
TMP = ROOT / "results" / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
PORT = 8300
os.environ.update(BANK_URL=f"http://localhost:{PORT}", BANK_DB=str(TMP / "bank.db"), BANK_LOG=str(TMP / "bank.log"))

sys.path.insert(0, str(ROOT))
from bank.bugs import SEEDED_BUGS  # noqa: E402

SEEDED_RULES = {rule for rule, _ in SEEDED_BUGS.values()}


class Bank:
    """Start the bank in a given mode for one measurement, then stop it."""

    def __init__(self, mode: str):
        self.mode = mode

    def __enter__(self):
        Path(os.environ["BANK_LOG"]).unlink(missing_ok=True)
        env = {**os.environ, "BANK_MODE": self.mode}
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "bank.app:app", "--port", str(PORT)],
                                     cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            try:
                requests.get(f"{os.environ['BANK_URL']}/health", timeout=1)
                return self
            except requests.RequestException:
                time.sleep(0.2)
        raise RuntimeError("bank did not start")

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait()


def rules_failed_by_pytest(test_file: str) -> set[str]:
    xml = TMP / "junit.xml"
    subprocess.run([sys.executable, "-m", "pytest", "-q", test_file, f"--junitxml={xml}", "-p", "no:cacheprovider"],
                   cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failed = set()
    for case in ET.parse(xml).iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            m = re.search(r"test_(R\d+)_", case.get("name", ""))
            if m:
                failed.add(m.group(1))
    return failed


def run_method(method: str) -> dict:
    out = {"method": method}
    test_file = None
    if method == "handwritten":
        test_file = "baseline/test_handwritten.py"
    elif method == "single_prompt":
        from baseline.single_prompt import generate
        with Bank("clean"):  # the spec is the same in both modes
            test_file, stats = generate(str(TMP / "single_prompt_tests.py"))
        out["stats"] = stats
    for mode in ("buggy", "clean"):
        with Bank(mode):
            if test_file:
                found = rules_failed_by_pytest(test_file)
            else:
                from agent.agent import TransQAAgent
                agent = TransQAAgent(reflection=(method == "agent"), on_event=lambda k, d: None)
                result = agent.run()
                found = {r["rule_id"] for r in result["reports"]}
                out.setdefault("stats", {})[mode] = result["stats"]
            out[mode] = sorted(found)
    hits = set(out["buggy"]) & SEEDED_RULES
    out["detection_rate"] = round(len(hits) / len(SEEDED_RULES), 3)
    out["false_alarms_clean"] = len(out["clean"])
    out["rule_coverage_hits"] = sorted(hits)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="handwritten,single_prompt,agent,agent_no_reflection")
    ap.add_argument("--runs", type=int, default=1)
    a = ap.parse_args()

    results = []
    for method in a.methods.split(","):
        for run in range(1, a.runs + 1):
            print(f"Running {method} (run {run}/{a.runs}) ...", flush=True)
            r = run_method(method.strip())
            r["run"] = run
            results.append(r)
            print(f"  detection {r['detection_rate']:.0%}, false alarms on clean bank: {r['false_alarms_clean']}")

    lines = ["| Method | Run | Bugs found (of 8) | Detection rate | False alarms (clean bank) | Rules found |",
             "|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['method']} | {r['run']} | {len(r['rule_coverage_hits'])} | {r['detection_rate']:.0%} | "
                     f"{r['false_alarms_clean']} | {', '.join(r['rule_coverage_hits']) or '-'} |")
    Path(ROOT / "results" / "summary.md").write_text("\n".join(lines) + "\n")
    Path(ROOT / "results" / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n" + "\n".join(lines))
    print("\nSaved results/summary.md and results/summary.json")


if __name__ == "__main__":
    main()
