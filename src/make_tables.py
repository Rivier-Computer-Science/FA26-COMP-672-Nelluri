"""Regenerate the report's tables and figures from saved results (no models are rerun).

    python -m src.make_tables --split test

Writes results/tables_{split}.md and results/fig_*.png.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .common import load_config, resolve  # noqa: E402


def fmt(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = resolve(cfg["paths"]["results_dir"])
    primary = cfg["eval"]["primary_metric"]

    summary = pd.read_csv(res / f"summary_{args.split}.csv")
    comps = pd.read_csv(res / f"comparisons_{args.split}.csv")
    lines = [f"# Results ({args.split})\n", "## Table 1. Mean metric per system, 95% bootstrap CI over job descriptions\n"]
    table = summary.assign(cell=[fmt(r.mean, r.ci_low, r.ci_high) for r in summary.itertuples()]).pivot(
        index="system", columns="metric", values="cell")
    order = [s for s in cfg["systems"] if s in table.index]
    lines.append(table.loc[order].to_markdown())
    lines.append(f"\n\n## Table 2. Paired differences on {primary} (proposed - baseline)\n")
    c = comps[comps["metric"] == primary].copy()
    c["difference [95% CI]"] = [f"{r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" for r in c.itertuples()]
    c["W/T/L"] = [f"{r.wins}/{r.ties}/{r.losses}" for r in c.itertuples()]
    lines.append(c[["baseline", "proposed", "difference [95% CI]", "W/T/L", "p_value", "n_queries"]].to_markdown(index=False))

    diag = res / f"diagnostic_substitution_summary_{args.split}.csv"
    if diag.exists():
        lines.append("\n\n## Table 3. Substitution diagnostic: mean rank drop of strongly relevant resumes\n")
        lines.append(pd.read_csv(diag).to_markdown(index=False))
    (res / f"tables_{args.split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Figure 1: primary metric per system with CIs
    s = summary[summary["metric"] == primary].set_index("system").loc[order]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(s.index, s["mean"], color="#4C72B0")
    ax.errorbar(s.index, s["mean"], yerr=[s["mean"] - s["ci_low"], s["ci_high"] - s["mean"]], fmt="none", ecolor="black", capsize=4)
    ax.set_ylabel(primary)
    ax.set_ylim(0, 1)
    ax.set_title(f"{primary} by system ({args.split}); bars = 95% bootstrap CI")
    fig.tight_layout()
    fig.savefig(res / f"fig_{primary.replace('@', '_at_')}_{args.split}.png", dpi=200)
    print(f"Wrote {res / f'tables_{args.split}.md'} and figure(s)")


if __name__ == "__main__":
    main()
