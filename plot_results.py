"""Rebuild the paired passage comparison and the training curves."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, TEAL, RUST = "#122E44", "#00746D", "#AC4123"
BLUE = "#426BB0"


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE5EA", linewidth=.8)
    ax.tick_params(colors=NAVY, length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot(folder):
    rows = read_csv(folder / "metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    fig.subplots_adjust(left=.052, right=.98, top=.75, bottom=.19, wspace=.15)
    fig.text(.02, .91, "Mozart 40   /   Active error improvement (dB)", color=NAVY, weight="bold", fontsize=17)
    fig.text(.02, .83, "Higher is better. Within each panel, passages are sorted by the uniform gain result.", color=NAVY)
    for ax, split, title in zip(axes, ["test", "check"], ["Original benchmark", "Additional passages"]):
        style(ax)
        records = {(r["id"], r["method"]): float(r["improvement_db"]) for r in rows
                   if r["split"] == split and r["improvement_db"]}
        ids = sorted([i for i, m in records if m == "M1"], key=lambda i: records[i, "M1"])
        x = np.arange(1, len(ids)+1)
        ax.axhline(0, color=NAVY, lw=.9)
        for name, label, color, marker in [
                ("M1", "Uniform", BLUE, "o"), ("M2", "Static bands", RUST, "D"),
                ("M3", "Neural bands", TEAL, "^")]:
            values = [records[i, name] for i in ids]
            ax.scatter(x, values, color=color, label=name+"   "+label, marker=marker, s=38,
                       edgecolors="white", linewidths=.6)
        ax.set_title(f"{title}   /   n = {len(ids)}", loc="left", weight="bold", color=NAVY, pad=8)
        ax.set_xlim(0, len(x)+1)
        ax.set_xticks([1, *range(10 if len(x)>30 else 5, len(x)-2, 10 if len(x)>30 else 5), len(x)])
    lo, hi = zip(*(ax.get_ylim() for ax in axes))
    for ax in axes:
        ax.set_ylim(min(lo), max(hi))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(folder / "mozart.png", dpi=165)
    plt.close(fig)

    history = read_csv(folder / "history.csv")
    best = json.loads((folder / "training.json").read_text())["best_epoch"]
    epoch = [int(r["epoch"]) for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, color in zip(axes, ["train", "validation"], [BLUE, TEAL]):
        style(ax)
        values = [float(r[key]) for r in history]
        ax.plot(epoch, values, lw=2, color=color)
        ax.axvline(best, color=RUST, lw=1, ls="--")
        ax.scatter([best], [values[best-1]], color=RUST, zorder=4)
        ax.set_title(key.capitalize()+" objective", loc="left", color=NAVY, weight="bold")
        ax.set_xlabel(f"Epoch   /   selected {best}", color=NAVY)
        ax.ticklabel_format(axis="y", useOffset=False)
    fig.tight_layout(pad=1.5)
    fig.savefig(folder / "training.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("build/results"))
    plot(parser.parse_args().folder)
