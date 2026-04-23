from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import math
import statistics

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("/Users/brian.calcutt/code/personal/strava/out")


def mmss_to_sec(value: str) -> float:
    minutes, seconds = value.split(":")
    return int(minutes) * 60 + int(seconds)


def sec_to_mmss(value: float) -> str:
    total = int(round(value))
    minutes = total // 60
    seconds = total % 60
    return f"{minutes}:{seconds:02d}"


@dataclass
class Race:
    name: str
    date: str
    distance_mi: float
    elapsed: str
    moving: str
    avg_gap: str
    gap_splits: list[tuple[float, str]]
    color: str

    @property
    def split_distances(self) -> np.ndarray:
        return np.array([distance for distance, _ in self.gap_splits], dtype=float)

    @property
    def split_gap_sec(self) -> np.ndarray:
        return np.array([mmss_to_sec(gap) for _, gap in self.gap_splits], dtype=float)

    @property
    def cumulative_distance(self) -> np.ndarray:
        return np.cumsum(self.split_distances)

    @property
    def split_gap_time_sec(self) -> np.ndarray:
        return self.split_distances * self.split_gap_sec

    @property
    def cumulative_gap_time_sec(self) -> np.ndarray:
        return np.cumsum(self.split_gap_time_sec)

    @property
    def avg_gap_sec(self) -> float:
        return mmss_to_sec(self.avg_gap)

    def quartile_gap_times(self) -> list[float]:
        markers = [self.distance_mi * frac for frac in (0.25, 0.5, 0.75, 1.0)]
        cumulative_d = self.cumulative_distance
        cumulative_t = self.cumulative_gap_time_sec
        prior_d = np.concatenate(([0.0], cumulative_d[:-1]))
        prior_t = np.concatenate(([0.0], cumulative_t[:-1]))

        totals = []
        for marker in markers:
            for i, end_d in enumerate(cumulative_d):
                start_d = prior_d[i]
                if marker <= end_d + 1e-9:
                    fraction = (marker - start_d) / self.split_distances[i]
                    total_t = prior_t[i] + fraction * self.split_gap_time_sec[i]
                    totals.append(total_t)
                    break
        return [totals[0], totals[1] - totals[0], totals[2] - totals[1], totals[3] - totals[2]]

    def summary_metrics(self) -> dict[str, float | str]:
        quartiles = self.quartile_gap_times()
        half_1 = quartiles[0] + quartiles[1]
        half_2 = quartiles[2] + quartiles[3]
        return {
            "name": self.name,
            "avg_gap_sec": self.avg_gap_sec,
            "q1_sec": quartiles[0],
            "q2_sec": quartiles[1],
            "q3_sec": quartiles[2],
            "q4_sec": quartiles[3],
            "half1_sec": half_1,
            "half2_sec": half_2,
            "q4_vs_q1_sec": quartiles[3] - quartiles[0],
            "half2_vs_half1_sec": half_2 - half_1,
            "gap_sd_sec": statistics.pstdev(self.split_gap_sec),
        }


RACES = [
    Race(
        name="Golden Gate 50K",
        date="2022-11-19",
        distance_mi=32.42,
        elapsed="5:57:36",
        moving="5:44:47",
        avg_gap="9:37",
        color="#d95f02",
        gap_splits=[
            (1.0, "8:52"),
            (1.0, "8:11"),
            (1.0, "8:36"),
            (1.0, "8:13"),
            (1.0, "9:23"),
            (1.0, "8:56"),
            (1.0, "9:01"),
            (1.0, "7:46"),
            (1.0, "8:26"),
            (1.0, "8:47"),
            (1.0, "9:20"),
            (1.0, "8:55"),
            (1.0, "8:46"),
            (1.0, "7:43"),
            (1.0, "9:18"),
            (1.0, "5:44"),
            (1.0, "8:26"),
            (1.0, "9:39"),
            (1.0, "10:55"),
            (1.0, "10:20"),
            (1.0, "9:59"),
            (1.0, "10:20"),
            (1.0, "12:46"),
            (1.0, "13:28"),
            (1.0, "11:50"),
            (1.0, "11:28"),
            (1.0, "11:43"),
            (1.0, "11:25"),
            (1.0, "11:14"),
            (1.0, "10:16"),
            (1.0, "10:08"),
            (1.0, "9:55"),
            (0.42, "8:49"),
        ],
    ),
    Race(
        name="Skyline 50K",
        date="2025-08-03",
        distance_mi=31.21,
        elapsed="5:39:49",
        moving="5:29:32",
        avg_gap="9:28",
        color="#1b9e77",
        gap_splits=[
            (1.0, "7:50"),
            (1.0, "7:36"),
            (1.0, "8:14"),
            (1.0, "7:56"),
            (1.0, "8:55"),
            (1.0, "8:22"),
            (1.0, "8:04"),
            (1.0, "8:30"),
            (1.0, "9:05"),
            (1.0, "7:38"),
            (1.0, "8:09"),
            (1.0, "8:06"),
            (1.0, "7:58"),
            (1.0, "9:31"),
            (1.0, "11:09"),
            (1.0, "8:27"),
            (1.0, "9:22"),
            (1.0, "9:27"),
            (1.0, "10:46"),
            (1.0, "9:16"),
            (1.0, "10:29"),
            (1.0, "10:34"),
            (1.0, "10:37"),
            (1.0, "9:50"),
            (1.0, "10:41"),
            (1.0, "10:45"),
            (1.0, "10:54"),
            (1.0, "11:20"),
            (1.0, "13:11"),
            (1.0, "12:41"),
            (1.0, "9:52"),
            (0.21, "10:42"),
        ],
    ),
    Race(
        name="Montara 50K",
        date="2026-02-21",
        distance_mi=30.84,
        elapsed="5:42:38",
        moving="5:37:34",
        avg_gap="9:45",
        color="#7570b3",
        gap_splits=[
            (1.0, "7:29"),
            (1.0, "8:02"),
            (1.0, "8:10"),
            (1.0, "8:33"),
            (1.0, "8:16"),
            (1.0, "8:21"),
            (1.0, "8:17"),
            (1.0, "8:10"),
            (1.0, "8:41"),
            (1.0, "8:22"),
            (1.0, "8:39"),
            (1.0, "9:03"),
            (1.0, "9:40"),
            (1.0, "8:43"),
            (1.0, "9:11"),
            (1.0, "9:03"),
            (1.0, "9:20"),
            (1.0, "9:24"),
            (1.0, "11:02"),
            (1.0, "10:36"),
            (1.0, "10:39"),
            (1.0, "11:17"),
            (1.0, "11:00"),
            (1.0, "11:55"),
            (1.0, "11:22"),
            (1.0, "11:53"),
            (1.0, "12:44"),
            (1.0, "11:50"),
            (1.0, "11:44"),
            (1.0, "11:47"),
            (0.84, "11:53"),
        ],
    ),
]


def write_summary_csv(races: list[Race]) -> None:
    rows = []
    for race in races:
        metrics = race.summary_metrics()
        rows.append(
            {
                "race": metrics["name"],
                "avg_gap": sec_to_mmss(metrics["avg_gap_sec"]),
                "q1_gap_time": sec_to_mmss(metrics["q1_sec"]),
                "q2_gap_time": sec_to_mmss(metrics["q2_sec"]),
                "q3_gap_time": sec_to_mmss(metrics["q3_sec"]),
                "q4_gap_time": sec_to_mmss(metrics["q4_sec"]),
                "half1_gap_time": sec_to_mmss(metrics["half1_sec"]),
                "half2_gap_time": sec_to_mmss(metrics["half2_vs_half1_sec"] + metrics["half1_sec"]),
                "q4_minus_q1": sec_to_mmss(abs(metrics["q4_vs_q1_sec"])),
                "half2_minus_half1": sec_to_mmss(abs(metrics["half2_vs_half1_sec"])),
                "gap_split_sd": sec_to_mmss(metrics["gap_sd_sec"]),
            }
        )
        rows[-1]["q4_minus_q1_sign"] = "+" if metrics["q4_vs_q1_sec"] >= 0 else "-"
        rows[-1]["half2_minus_half1_sign"] = "+" if metrics["half2_vs_half1_sec"] >= 0 else "-"

    with (OUT_DIR / "gap_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_gap_lines(races: list[Race]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))
    for race in races:
        midpoints = race.cumulative_distance - race.split_distances / 2
        ax.plot(midpoints, race.split_gap_sec / 60.0, marker="o", lw=2, ms=4, color=race.color, label=f"{race.name} ({race.avg_gap} avg)")

    ax.set_title("Grade-Adjusted Pace By Mile")
    ax.set_xlabel("Distance (mi)")
    ax.set_ylabel("GAP (min/mi)")
    ax.invert_yaxis()
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gap_by_mile.png", dpi=180)
    plt.close(fig)


def plot_even_pace_deviation(races: list[Race]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6))
    for race in races:
        expected = race.cumulative_distance * race.avg_gap_sec
        deviation_minutes = (race.cumulative_gap_time_sec - expected) / 60.0
        ax.plot(race.cumulative_distance, deviation_minutes, lw=2.5, color=race.color, label=race.name)

    ax.axhline(0, color="#444444", lw=1, alpha=0.8)
    ax.set_title("Cumulative GAP Time Vs Each Race's Own Even-GAP Projection")
    ax.set_xlabel("Distance (mi)")
    ax.set_ylabel("Minutes Ahead / Behind Even GAP")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gap_even_pace_deviation.png", dpi=180)
    plt.close(fig)


def plot_quartiles(races: list[Race]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    quartile_labels = ["Q1", "Q2", "Q3", "Q4"]
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(quartile_labels))
    width = 0.24

    for idx, race in enumerate(races):
        quartile_gap_pace = []
        quartile_dist = race.distance_mi / 4
        for quarter_time in race.quartile_gap_times():
            quartile_gap_pace.append(quarter_time / quartile_dist / 60.0)
        ax.bar(x + (idx - 1) * width, quartile_gap_pace, width=width, color=race.color, label=race.name)

    ax.set_xticks(x)
    ax.set_xticklabels(quartile_labels)
    ax.set_ylabel("Average GAP (min/mi)")
    ax.set_title("Quartile-Level GAP Pace")
    ax.invert_yaxis()
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gap_quartiles.png", dpi=180)
    plt.close(fig)


def print_console_summary(races: list[Race]) -> None:
    def metric_line(race: Race) -> str:
        metrics = race.summary_metrics()
        q4_q1 = metrics["q4_vs_q1_sec"]
        half = metrics["half2_vs_half1_sec"]
        q4_q1_txt = f"{'+' if q4_q1 >= 0 else '-'}{sec_to_mmss(abs(q4_q1))}"
        half_txt = f"{'+' if half >= 0 else '-'}{sec_to_mmss(abs(half))}"
        return (
            f"{race.name}: avg GAP {race.avg_gap}, "
            f"Q4-Q1 {q4_q1_txt}, "
            f"H2-H1 {half_txt}, "
            f"split SD {sec_to_mmss(metrics['gap_sd_sec'])}"
        )

    for race in races:
        print(metric_line(race))


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    write_summary_csv(RACES)
    plot_gap_lines(RACES)
    plot_even_pace_deviation(RACES)
    plot_quartiles(RACES)
    print_console_summary(RACES)


if __name__ == "__main__":
    main()
