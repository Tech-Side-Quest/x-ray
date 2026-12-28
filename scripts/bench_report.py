"""Render a synthetic benchmark (data/bench/<tag>/results.json) as Markdown tables. Usage: bench_report.py <tag> [metric ...]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOWER = {"mae_observable", "unresolved", "false_confident_rate", "temporal_error", "outside_modification", "fallback"}


def fmt(m, v):
    if v is None:
        return "—"
    if m == "psnr_observable":
        return "exact" if v >= 99 else f"{v:.2f}"
    if m in ("coverage_observed", "unresolved", "unobservable_flagged", "fallback"):
        return f"{100 * v:.1f}%"
    if m == "false_confident_rate":
        return f"{100 * v:.2f}%"
    if m == "fps":
        return f"{v:.1f}"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def table(res, metric):
    rows = res["rows"]
    methods = list(res["meta"]["methods"])
    scenes = list(dict.fromkeys(r["scene"] for r in rows))
    get = {(r["scene"], r["method"]): r for r in rows}
    out = [f"| scene | {' | '.join(methods)} |", "|---|" + "---:|" * len(methods)]
    for s in scenes:
        vals = [get.get((s, m), {}).get(metric) for m in methods]
        fin = [v for v in vals if v is not None]
        best = (min(fin) if metric in LOWER else max(fin)) if len(fin) > 1 else None
        cells = [("**" + fmt(metric, v) + "**") if (v is not None and best is not None and abs(v - best) < 1e-9) else fmt(metric, v) for v in vals]
        out.append(f"| {s} | {' | '.join(cells)} |")
    return "\n".join(out)


def means(res):
    rows = res["rows"]
    methods = list(res["meta"]["methods"])
    out = ["| method | mean PSNR obs (dB, exact capped at 60) | mean recovered | mean false-confident | mean temporal | mean fps |", "|---|---:|---:|---:|---:|---:|"]
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        avg = lambda k, f=lambda v: v: sum(f(r[k]) for r in rs if r[k] is not None) / max(1, sum(r[k] is not None for r in rs))
        out.append(f"| {m} | {avg('psnr_observable', lambda v: min(v, 60)):.2f} | {100 * avg('coverage_observed'):.1f}% | "
                   f"{100 * avg('false_confident_rate'):.2f}% | {avg('temporal_error'):.2f} | {avg('fps'):.1f} |")
    return "\n".join(out)


if __name__ == "__main__":
    tag = sys.argv[1]
    metrics = sys.argv[2:] or ["psnr_observable", "coverage_observed", "false_confident_rate"]
    res = json.loads((ROOT / "data" / "bench" / tag / "results.json").read_text())
    print(f"### `{tag}` · T={res['meta']['T']} · {res['meta']['resolution'][0]}×{res['meta']['resolution'][1]} · {res['meta']['created']}\n")
    print(means(res) + "\n")
    for m in metrics:
        print(f"#### {m}\n\n{table(res, m)}\n")
