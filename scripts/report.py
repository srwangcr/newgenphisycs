"""Resume los logs JSONL congelados y el veredicto del contrato."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/milestones.jsonl")
    ap.add_argument("--report", default="reports/milestone_report.json")
    args = ap.parse_args()

    if os.path.exists(args.report):
        with open(args.report) as f:
            rep = json.load(f)
        print("=== Veredicto del contrato ===")
        print("commit:", rep.get("commit"))
        print("seed:", rep.get("seed"))
        print("contract_pass:", rep.get("contract_pass"))
        for k, v in rep.get("results", {}).items():
            print(f"  {k}: pass={v.get('pass')}")
    if os.path.exists(args.log):
        with open(args.log) as f:
            lines = [json.loads(line) for line in f if line.strip()]
        print("=== Modos registrados ===")
        for mode, n in Counter(r.get("mode") for r in lines).items():
            print(f"  {mode}: {n}")
        commits = sorted({r.get("commit") for r in lines})
        seeds = sorted({r.get("seed") for r in lines})
        print("commits:", commits, "seeds:", seeds)


if __name__ == "__main__":
    main()
