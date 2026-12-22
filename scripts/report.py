"""Resume y audita la consistencia de los logs JSONL canónicos y el veredicto del contrato.

Uso:
    python scripts/report.py                       # lee logs/ y reports/
    python scripts/report.py --logs-dir <dir> --report <file>
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANONICAL_LOGS = ("baseline.jsonl", "train.jsonl", "eval.jsonl", "benchmarks.jsonl", "milestones.jsonl")


def read_jsonl(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def git_rev(ref: str) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default="logs", help="Directorio con los JSONL canónicos")
    ap.add_argument("--log", default=None, help="Log de hitos (por defecto <logs-dir>/milestones.jsonl)")
    ap.add_argument("--report", default="reports/milestone_report.json")
    ap.add_argument("--allow-mismatch", action="store_true", help="No abortar si hay inconsistencia")
    args = ap.parse_args()

    log_dir = os.path.abspath(args.logs_dir)
    log_path = os.path.abspath(args.log or os.path.join(log_dir, "milestones.jsonl"))
    report_path = os.path.abspath(args.report)

    errors = []
    if not os.path.exists(report_path):
        errors.append(f"no existe reporte: {report_path}")
    if not os.path.exists(log_path):
        errors.append(f"no existe log: {log_path}")

    rep = json.load(open(report_path)) if os.path.exists(report_path) else {}
    lines = read_jsonl(log_path) if os.path.exists(log_path) else []

    print("=== Archivos leídos ===")
    print("logs_dir:", log_dir)
    print("log:", log_path)
    print("report:", report_path)
    print("HEAD:", git_rev("HEAD"), " HEAD^:", git_rev("HEAD^"))

    if rep and lines:
        print("\n=== Veredicto del contrato ===")
        print("commit:", rep.get("commit"))
        print("seed:", rep.get("seed"))
        print("contract_pass:", rep.get("contract_pass"))
        for k, v in rep.get("results", {}).items():
            print(f"  {k}: pass={v.get('pass')}")
        h1 = rep.get("results", {}).get("hito1_speedup", {})
        if "mean_speedup" in h1:
            print(f"  hito1 mean_speedup={h1['mean_speedup']:.4f}x")

        print("\n=== Modos registrados en milestones.jsonl ===")
        for mode, n in Counter(r.get("mode") for r in lines).items():
            print(f"  {mode}: {n}")

        # Auditoría de integridad: un único commit y seed en TODA la evidencia canónica
        all_rows = []
        for name in CANONICAL_LOGS:
            p = os.path.join(log_dir, name)
            if os.path.exists(p):
                all_rows.extend(read_jsonl(p))
        commits = sorted({r.get("commit") for r in all_rows})
        seeds = sorted({r.get("seed") for r in all_rows})
        print("commits:", commits, "seeds:", seeds)

        if len(commits) != 1:
            errors.append(f"múltiples commits en logs/: {commits}")
        elif commits[0] != rep.get("commit"):
            errors.append(f"commit del reporte ({rep.get('commit')}) != commit de logs/ ({commits[0]})")
        if len(seeds) != 1 or seeds[0] != rep.get("seed"):
            errors.append(f"seeds inconsistentes: logs={seeds}, report={rep.get('seed')}")

        summaries = [r for r in lines if r.get("mode") == "milestone_summary"]
        if len(summaries) != 1:
            errors.append(f"se esperaba 1 línea milestone_summary, hay {len(summaries)}")
        else:
            note = summaries[0].get("notes", "")
            expected = f"contract_pass={rep.get('contract_pass')}"
            if expected not in note:
                errors.append(f"milestone_summary notes='{note}' no coincide con {expected}")
            if summaries[0].get("commit") != rep.get("commit"):
                errors.append("commit de milestone_summary != commit del reporte")
            if summaries[0].get("conservation_residual") != rep["results"]["hito5_physical_sanity"]["surrogate_conservation_residual"]:
                errors.append("conservation_residual de milestone_summary != hito5 del reporte")

        for name in ("benchmark_report.json", "validation_report.json"):
            p = os.path.join(os.path.dirname(report_path), name)
            if os.path.exists(p):
                d = json.load(open(p))
                if d.get("commit") != rep.get("commit"):
                    errors.append(f"{name} tiene commit {d.get('commit')} != {rep.get('commit')}")

    if errors:
        print("\n!!! FALLO DE INTEGRIDAD:")
        for e in errors:
            print("  -", e)
        if not args.allow_mismatch:
            sys.exit(1)
    else:
        print("\nINTEGRIDAD OK: commit, seed, reportes y milestone_summary consistentes (una sola corrida)")


if __name__ == "__main__":
    main()
