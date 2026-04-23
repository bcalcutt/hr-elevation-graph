from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("/Users/brian.calcutt/code/personal/strava/out")


RACES = {
    "Skyline 50K": {
        "avg_hr": 143,
        "open_hr": [138, 147, 145, 151],
        "color": "#1b9e77",
    },
    "Montara 50K": {
        "avg_hr": 149,
        "open_hr": [152, 156, 153, 157],
        "color": "#7570b3",
    },
}


def plot_avg_hr() -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(RACES.keys())
    vals = [RACES[name]["avg_hr"] for name in names]
    colors = [RACES[name]["color"] for name in names]
    bars = ax.bar(names, vals, color=colors, width=0.55)
    ax.set_ylabel("Average HR (bpm)")
    ax.set_title("Average Heart Rate")
    ax.set_ylim(130, 160)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.6, str(val), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hr_avg_compare.png", dpi=180)
    plt.close(fig)


def plot_opening_hr() -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    miles = np.array([1, 2, 3, 4])
    for name, info in RACES.items():
        ax.plot(miles, info["open_hr"], marker="o", lw=2.5, ms=6, color=info["color"], label=name)
    ax.set_xticks(miles)
    ax.set_xlabel("Mile")
    ax.set_ylabel("Heart Rate (bpm)")
    ax.set_title("Opening HR Pattern (First 4 Miles)")
    ax.set_ylim(130, 162)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hr_opening_compare.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    plot_avg_hr()
    plot_opening_hr()


if __name__ == "__main__":
    main()
