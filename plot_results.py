"""Plot every eligible Mozart passage, keeping each M1/M2 pair together."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, TEAL, ORANGE = "#142C42", "#007770", "#B44820"
GRID = "#D9E2E6"


def plot(folder):
    with (folder / "metrics.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.75, 1]})
    fig.subplots_adjust(left=.072, right=.98, top=.73, bottom=.21, wspace=.26)
    fig.text(.02, .91, "Mozart 40   /   Held-out passages", color=NAVY, weight="bold", fontsize=18)
    fig.text(.02, .825, "Each pair represents one 12-second passage, ordered by the uniform result within each panel.",
             color=NAVY, fontsize=11)
    for ax, key, title in zip(axes, ("improvement_db", "rest_change_pct"),
                              ("Active error improvement (dB)    ↑ better", "Rest change (% RMS)    ↓ better")):
        series = [{r["id"]: float(r[key]) for r in rows if r["method"] == m and r[key]}
                  for m in ("M1", "M2")]
        ids = sorted(series[0], key=series[0].get)
        x = np.arange(len(ids)) + 1
        m1, m2 = [np.array([d[i] for i in ids]) for d in series]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.axhline(0, color=NAVY, lw=1)
        ax.vlines(x, m1, m2, color="#899EAA", lw=1.2)
        ax.scatter(x, m1, color=TEAL, s=33, marker="o", label="M1   Uniform", zorder=3)
        ax.scatter(x, m2, color=ORANGE, s=26, marker="D", label="M2   Six bands", zorder=4,
                   edgecolors="white", linewidths=.55)
        ax.set_title(title, loc="left", color=NAVY, weight="bold", fontsize=11, pad=12)
        ax.set_xlim(0, len(x)+1)
        ax.set_xticks([1, *range(10 if len(x)>30 else 5, len(x)-2, 10 if len(x)>30 else 5), len(x)])
        ax.tick_params(length=0, labelcolor=NAVY, pad=6)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.045, .01),
               ncol=2, frameon=False, labelcolor=NAVY)
    fig.text(.98, .065, "A passage can contain both activity and rest.", ha="right", color=NAVY)
    fig.savefig(folder / "mozart.png", dpi=165, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("build/results"))
    plot(parser.parse_args().folder)
