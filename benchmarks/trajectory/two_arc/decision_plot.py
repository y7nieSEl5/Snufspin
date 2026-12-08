"""Plot the held-out decision diagnostic from scored view records."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .ad_examples import jsonl
from .benchmark import time_bucket


def panel(ax, rows, title):
    pairs = np.array([(r["arms"]["frozen"]["landing_m"],
                       r["arms"]["shared"]["landing_m"] - r["arms"]["frozen"]["landing_m"])
                      for r in rows if r["arms"]["shared"]["status"] == "accepted"])
    ax.axhline(0., color="#445665", linewidth=.8)
    for threshold in (-.25, .25):
        ax.axhline(threshold, color="#7f8e98", linewidth=.7, linestyle="--")
    ax.set_title(title, loc="left", fontsize=10)
    if len(pairs):
        x, y = pairs.T
        ax.hexbin(x, y, gridsize=(35, 26), extent=(0, 4, -3, 3),
                   cmap="Blues", mincnt=1, bins="log", linewidths=0.)
        clipped = ((x > 4) | (np.abs(y) > 3)).sum()
        ax.text(.97, .96, f"{len(pairs):,}/{len(rows):,} fit   •   {clipped:,} outside axes",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#4b5d68")
    else:
        ax.text(.5, .5, "No accepted joint fits", ha="center", transform=ax.transAxes)
    ax.set(xlim=(0, 4), ylim=(-3, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs, jitter = defaultdict(list), defaultdict(list)
    for r in jsonl(args.views):
        runs[r["condition"], r["clock"], r["window"]].append(r)
        if r["clock"] == "jitter" and r["window"] == "150":
            jitter[r["condition"], time_bucket(r)].append(r)

    fig, axes = plt.subplots(4, 4, figsize=(15, 11), sharex=True, sharey=True, layout="constrained")
    for row, (clock, condition) in enumerate((("exact", "clean"), ("exact", "wrong_track"),
                                              ("jitter", "clean"), ("jitter", "wrong_track"))):
        for col, name in enumerate(("50", "100", "150", "full")):
            window = name + " ms" if name != "full" else "Full rebound"
            title = f"{clock.capitalize()} · {condition.replace('_', ' ')} · {window}"
            panel(axes[row, col], runs[condition, clock, name], title)
    fig.suptitle("When does the rebound improve the one-arc landing?", fontsize=17, weight="bold")
    fig.supxlabel("Frozen one-arc landing error (m)")
    fig.supylabel("Change after shared fit (m) · negative is better")
    fig.savefig(args.output, dpi=160, facecolor="#fbfcfd")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), sharex=True, sharey=True, layout="constrained")
    for row, condition in enumerate(("clean", "wrong_track")):
        timings = (("within_half_frame", "≤½ frame"), ("half_to_one_frame", "½–1 frame"),
                   ("over_one_frame", ">1 frame"))
        for col, (bucket, title) in enumerate(timings):
            panel(axes[row, col], jitter[condition, bucket], f"{condition.replace('_', ' ').capitalize()} · {title}")
    fig.suptitle("Effect of contact-mark error with 150 ms of rebound", fontsize=15, weight="bold")
    fig.supxlabel("Frozen one-arc landing error (m)")
    fig.supylabel("Change after shared fit (m) · negative is better")
    fig.savefig(args.output.with_name(args.output.stem + "-timing" + args.output.suffix),
                dpi=160, facecolor="#fbfcfd")


if __name__ == "__main__":
    main()
