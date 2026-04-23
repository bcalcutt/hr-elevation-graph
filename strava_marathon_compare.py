from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/Users/brian.calcutt/code/personal/strava")
OUT_DIR = ROOT / "out"
DOWNLOADS = Path("/Users/brian.calcutt/Downloads")


def pace_to_minutes(value: str) -> float:
    minutes, seconds = value.split(":")
    return int(minutes) + int(seconds) / 60


def minutes_to_label(value: float) -> str:
    total_seconds = int(round(value * 60))
    minutes, seconds = divmod(total_seconds, 60)
    return f"{minutes}:{seconds:02d}"


RACES: dict[str, dict[str, object]] = {
    "Boston 2026": {
        "hr_color": "#1f6f8b",
        "elev_color": "#9ecae1",
        "official_time": "3:25:11",
        "gpx_path": DOWNLOADS / "2026_Boston_Marathon_.gpx",
        "distances": [1.0] * 26 + [0.44],
        "hr": [
            169, 185, 184, 184, 188, 194, 196, 192, 191, 193, 192, 193, 191, 192,
            187, 184, 183, 184, 188, 184, 189, 179, 177, 178, 183, 191, 196,
        ],
    },
    "OC 2024": {
        "hr_color": "#d97706",
        "elev_color": "#f7b267",
        "official_time": "3:17:10",
        "gpx_path": DOWNLOADS / "OC_Marathon_.gpx",
        "distances": [1.0] * 26 + [0.40],
        "hr": [
            165, 173, 181, 183, 183, 182, 184, 182, 179, 183, 186, 188, 180, 180,
            183, 179, 174, 173, 184, 180, 191, 187, 185, 196, 194, 201, 204,
        ],
    },
    "CIM 2022": {
        "hr_color": "#7c3aed",
        "elev_color": "#c4b5fd",
        "official_time": "3:25:39",
        "gpx_path": DOWNLOADS / "CIM_2022.gpx",
        "distances": [0.49, 1.0, 1.0, 1.0, 0.53] + [1.0] * 22 + [0.32],
        "hr": [
            171, 183, 186, 181, 181, 179, 182, 177, 179, 176, 168, 175, 171, 178,
            175, 181, 185, 185, 180, 183, 180, 173, 180, 176, 186, 192, 194, 195,
        ],
    },
}


def parse_hr_frame(name: str, payload: dict[str, object]) -> pd.DataFrame:
    distances = np.array(payload["distances"], dtype=float)
    hr = np.array(payload["hr"], dtype=float)
    frame = pd.DataFrame({"segment_distance_mi": distances, "hr_bpm": hr})
    frame["distance_end_mi"] = frame["segment_distance_mi"].cumsum()
    frame["distance_mid_mi"] = frame["distance_end_mi"] - frame["segment_distance_mi"] / 2
    frame["hr_rolling_3"] = frame["hr_bpm"].rolling(window=3, center=True, min_periods=1).mean()
    frame["race"] = name
    return frame


def parse_gpx_profile(path: Path) -> pd.DataFrame:
    ns = {"gpx": "http://www.topografix.com/GPX/1/1"}
    root = ET.parse(path).getroot()
    points: list[dict[str, float]] = []

    for trkpt in root.findall(".//gpx:trkpt", ns):
        lat = trkpt.attrib.get("lat")
        lon = trkpt.attrib.get("lon")
        ele = trkpt.find("gpx:ele", ns)
        if lat is None or lon is None or ele is None or ele.text is None:
            continue
        points.append(
            {
                "lat": float(lat),
                "lon": float(lon),
                "elevation_ft": float(ele.text) * 3.28084,
            }
        )

    if not points:
        raise ValueError(f"No GPX points found in {path}")

    df = pd.DataFrame(points)
    lat1 = np.radians(df["lat"].shift())
    lat2 = np.radians(df["lat"])
    dlat = lat2 - lat1
    dlon = np.radians(df["lon"] - df["lon"].shift())
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    segment_m = 2 * 6371000 * np.arcsin(np.sqrt(a.fillna(0)))
    df["distance_mi"] = segment_m.cumsum() / 1609.344
    df["elevation_relative_ft"] = df["elevation_ft"] - df["elevation_ft"].iloc[0]
    df["elevation_smoothed_ft"] = df["elevation_ft"].rolling(window=21, center=True, min_periods=1).mean()
    df["elevation_smoothed_relative_ft"] = (
        df["elevation_smoothed_ft"] - df["elevation_smoothed_ft"].iloc[0]
    )
    return df[["distance_mi", "elevation_ft", "elevation_relative_ft", "elevation_smoothed_ft", "elevation_smoothed_relative_ft"]]


def make_summary(hr_frames: dict[str, pd.DataFrame]) -> Path:
    rows = []
    for name, payload in RACES.items():
        df = hr_frames[name]
        first_half = df.loc[df["distance_mid_mi"] <= 13.1, "hr_bpm"].mean()
        second_half = df.loc[df["distance_mid_mi"] > 13.1, "hr_bpm"].mean()
        rows.append(
            {
                "race": name,
                "official_time": payload["official_time"],
                "distance_mi": round(df["segment_distance_mi"].sum(), 2),
                "avg_hr": round(np.average(df["hr_bpm"], weights=df["segment_distance_mi"]), 1),
                "first_half_hr": round(first_half, 1),
                "second_half_hr": round(second_half, 1),
                "second_minus_first_hr": round(second_half - first_half, 1),
            }
        )

    output_path = OUT_DIR / "marathon_hr_gap_summary.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def make_plot(hr_frames: dict[str, pd.DataFrame], elev_frames: dict[str, pd.DataFrame]) -> Path:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax_hr = plt.subplots(figsize=(13.5, 7.5), constrained_layout=True)
    ax_ele = ax_hr.twinx()

    for name, payload in RACES.items():
        hr = hr_frames[name]
        elev = elev_frames[name]

        ax_hr.plot(
            hr["distance_mid_mi"],
            hr["hr_bpm"],
            lw=1.0,
            alpha=0.22,
            color=payload["hr_color"],
            label=f"{name} HR detail",
            zorder=3,
        )
        ax_hr.plot(
            hr["distance_mid_mi"],
            hr["hr_rolling_3"],
            lw=3.0,
            color=payload["hr_color"],
            label=f"{name} HR ({payload['official_time']})",
            zorder=4,
        )
        ax_ele.plot(
            elev["distance_mi"],
            elev["elevation_smoothed_relative_ft"],
            lw=2.0,
            ls="--",
            alpha=0.8,
            color=payload["elev_color"],
            label=f"{name} elevation",
            zorder=1,
        )

    ax_hr.set_title("Marathon Comparison: Heart Rate with Course Profiles", fontsize=16)
    ax_hr.set_xlabel("Distance (miles)")
    ax_hr.set_ylabel("Heart Rate (bpm)")
    ax_hr.set_ylim(160, 206)
    ax_ele.set_ylabel("Elevation Change From Start (ft)")

    ax_hr.spines["top"].set_visible(False)
    ax_ele.spines["top"].set_visible(False)

    hr_handles, hr_labels = ax_hr.get_legend_handles_labels()
    ele_handles, ele_labels = ax_ele.get_legend_handles_labels()
    filtered = [
        (handle, label)
        for handle, label in zip(hr_handles + ele_handles, hr_labels + ele_labels)
        if "detail" not in label
    ]
    ax_hr.legend(
        [handle for handle, _ in filtered],
        [label for _, label in filtered],
        loc="upper right",
        frameon=True,
    )

    output_path = OUT_DIR / "marathon_hr_gap_compare_v4.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hr_frames = {name: parse_hr_frame(name, payload) for name, payload in RACES.items()}
    elev_frames = {name: parse_gpx_profile(payload["gpx_path"]) for name, payload in RACES.items()}
    plot_path = make_plot(hr_frames, elev_frames)
    summary_path = make_summary(hr_frames)
    print(plot_path)
    print(summary_path)


if __name__ == "__main__":
    main()
