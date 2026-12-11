"""Draw the reviewed states, both RallyClip inputs and the ±1.5 second RGB estimates."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from score import compare, states, summarize

ROOT = Path(__file__).parent
METHODS = {
    "rallyclip": "RallyClip",
    "rallyclip-players": "Calibrated poses",
    "spot-002-argmax-1.5s": "002 · top class",
    "spot-008-argmax-1.5s": "008 · top class",
    "spot-002-recall-1.5s": "002 · high recall",
    "spot-008-recall-1.5s": "008 · high recall",
}
INK, LIVE, MISSED, EXTRA, PAUSE = "#192E45", "#00786F", "#EBA841", "#BA4A48", "#E7ECF0"


def draw(records):
    fig, axes = plt.subplots(3, 1, figsize=(12.4, 9.7))
    fig.subplots_adjust(left=.201, right=.815, top=.805, bottom=.055, hspace=.47)
    fig.text(.045, .943, "Which parts of each minute survive the cut?", color=INK,
             fontsize=20, weight="bold")
    fig.text(.045, .903, "RallyClip uses its own poses or calibrated player tracks. E2E-Spot uses ±1.5 s windows.",
             color=INK, fontsize=11)
    labels = [(LIVE, "Live kept"), (MISSED, "Live cut"), (PAUSE, "Downtime cut"), (EXTRA, "Downtime kept")]
    fig.legend(handles=[Patch(color=c, label=t) for c, t in labels], ncol=4, frameon=False,
               loc="center left", bbox_to_anchor=(.035, .859), fontsize=10, labelcolor=INK)
    for ax, (key, title) in zip(axes, (("mar4", "Mar 4"), ("oct2", "Oct 2"), ("mar9", "Mar 9"))):
        row = records[key]
        methods = {k: v for k, v in METHODS.items() if k in row["live_s"]}
        ax.set(xlim=(0, 60), ylim=(len(methods) + .5, -1.6))
        ax.axis("off")
        ax.text(-15.2, -1., title, fontsize=12, color=INK, weight="bold", va="center")
        for x in range(0, 61, 10):
            ax.text(x, -1., f"{x}s", fontsize=9, color="#52677C", va="center", ha="center")
        for x, caption in [(65, "Live kept"), (74, "Pause cut")]:
            ax.text(x, -1., caption, fontsize=9, color=INK, va="center", ha="center", weight="bold")
        ax.text(-.9, 0, "Review", color=INK, ha="right", va="center", fontsize=10, weight="bold")
        for state, a, b in states(row["downtime_s"], row["duration_s"]):
            ax.barh(0, b-a, left=a, color=INK if state == "live" else PAUSE, height=.52)
        for y, (method, label) in enumerate(methods.items(), 1):
            ax.text(-.9, y, label, color=INK, ha="right", va="center", fontsize=10)
            parts = list(compare(key, method, row))
            for span in parts:
                a, b = span["start_s"], span["end_s"]
                live = span["state"] == "live"
                ax.barh(y, b-a, left=a, color=MISSED if live else PAUSE, height=.67)
                for start, stop in row["live_s"][method]:
                    start, stop = max(start, a), min(stop, b)
                    if start < stop:
                        ax.barh(y, stop-start, left=start, color=LIVE if live else EXTRA, height=.67)
            stats = summarize(parts, method, key)
            for x, k in [(65, "live_fraction"), (74, "downtime_fraction")]:
                ax.text(x, y, f"{stats[k]:.1%}", color=INK, fontsize=10, ha="center", va="center")
        for x in range(10, 60, 10):
            ax.plot([x, x], [-.4, len(methods) + .35], color="white", linewidth=.6, alpha=.75)
    fig.savefig(ROOT / "timeline.png", facecolor="white", dpi=150)


if __name__ == "__main__":
    draw(json.loads((ROOT / "intervals.json").read_text()))
