from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fitparse import FitFile


ROOT = Path("/Users/brian.calcutt/code/personal/strava")
OUT_DIR = ROOT / "out"
DOWNLOADS = Path.home() / "Downloads"


@dataclass(frozen=True)
class RaceFile:
    name: str
    path: Path
    color: str
    elevation_color: str


RACES = [
    RaceFile("Skyline 50K", DOWNLOADS / "Skyline_50K.fit", "#1f6f8b", "#9ecae1"),
    RaceFile("Montara 50K", DOWNLOADS / "Montara_50K.fit", "#d97706", "#f7b267"),
    RaceFile("Broken Arrow 48K", DOWNLOADS / "Broken_Arrow_Day_2_48K.fit", "#7c3aed", "#c4b5fd"),
]

CANYONS_GPX = DOWNLOADS / "2026 Canyons 50K.gpx"


def load_fit_records(path: Path) -> pd.DataFrame:
    fit = FitFile(str(path))
    rows: list[dict[str, object]] = []

    for message in fit.get_messages("record"):
        values = {field.name: field.value for field in message}
        timestamp = values.get("timestamp")
        heart_rate = values.get("heart_rate")
        distance = values.get("distance")
        altitude = values.get("enhanced_altitude")
        if altitude is None:
            altitude = values.get("altitude")

        if timestamp is None or distance is None:
            continue

        rows.append(
            {
                "timestamp": pd.Timestamp(timestamp),
                "heart_rate": float(heart_rate) if heart_rate is not None else np.nan,
                "distance_m": float(distance),
                "altitude_m": float(altitude) if altitude is not None else np.nan,
            }
        )

    if not rows:
        raise ValueError(f"No usable records found in {path}")

    df = pd.DataFrame(rows).sort_values("timestamp").drop_duplicates("timestamp")
    df["distance_mi"] = df["distance_m"] / 1609.344
    return df


def build_distance_series(raw: pd.DataFrame) -> pd.DataFrame:
    max_distance = raw["distance_mi"].max()
    distance_grid = np.arange(0, max_distance + 0.05, 0.05)
    indexed = raw.drop_duplicates("distance_mi").set_index("distance_mi").sort_index()

    resampled = (
        indexed[["heart_rate", "altitude_m"]]
        .reindex(indexed.index.union(distance_grid))
        .sort_index()
        .interpolate(method="index", limit_direction="both")
        .loc[distance_grid]
        .reset_index()
        .rename(columns={"index": "distance_mi"})
    )

    # Approximate a 10-minute rolling HR window in distance space using each race's mean pace.
    moving_minutes = (
        (raw["timestamp"].iloc[-1] - raw["timestamp"].iloc[0]).total_seconds() / 60
    )
    mean_pace_min_per_mi = moving_minutes / max_distance
    window_miles = 10 / mean_pace_min_per_mi
    window_points = max(1, int(round(window_miles / 0.05)))

    resampled["hr_rolling_10min"] = (
        resampled["heart_rate"].rolling(window=window_points, min_periods=1).mean()
    )
    resampled["altitude_ft"] = resampled["altitude_m"] * 3.28084
    resampled["elevation_profile_ft"] = (
        resampled["altitude_ft"].rolling(window=5, min_periods=1, center=True).mean()
    )
    return resampled


def load_gpx_profile(path: Path) -> pd.DataFrame:
    root = ET.parse(path).getroot()
    ns = {"gpx": "http://www.topografix.com/GPX/1/1"}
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
                "altitude_m": float(ele.text),
            }
        )

    if not points:
        raise ValueError(f"No track points found in {path}")

    df = pd.DataFrame(points)
    lat1 = np.radians(df["lat"].shift())
    lat2 = np.radians(df["lat"])
    dlat = lat2 - lat1
    dlon = np.radians(df["lon"] - df["lon"].shift())
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    segment_m = 2 * 6371000 * np.arcsin(np.sqrt(a.fillna(0)))
    df["distance_mi"] = segment_m.cumsum() / 1609.344
    df["altitude_ft"] = df["altitude_m"] * 3.28084
    df["elevation_profile_ft"] = (
        df["altitude_ft"].rolling(window=11, min_periods=1, center=True).mean()
    )
    return df


def summarize(distance_series: pd.DataFrame, raw: pd.DataFrame, label: str) -> dict[str, float | str]:
    midpoint = distance_series["distance_mi"].max() / 2
    first_half = distance_series.loc[distance_series["distance_mi"] <= midpoint, "hr_rolling_10min"].mean()
    second_half = distance_series.loc[distance_series["distance_mi"] > midpoint, "hr_rolling_10min"].mean()
    return {
        "race": label,
        "distance_mi": round(distance_series["distance_mi"].max(), 2),
        "avg_hr": round(raw["heart_rate"].mean(), 1),
        "peak_10min_hr": round(distance_series["hr_rolling_10min"].max(), 1),
        "first_half_rolling_hr": round(first_half, 1),
        "second_half_rolling_hr": round(second_half, 1),
        "second_minus_first_half": round(second_half - first_half, 1),
    }


def make_plot(series_by_race: dict[str, pd.DataFrame]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax_hr = plt.subplots(figsize=(13, 7), constrained_layout=True)
    ax_ele = ax_hr.twinx()

    for race in RACES:
        df = series_by_race[race.name]
        ax_hr.plot(
            df["distance_mi"],
            df["heart_rate"],
            lw=1.0,
            alpha=0.22,
            color=race.color,
            label=f"{race.name} HR detail",
            zorder=2,
        )
        ax_hr.plot(
            df["distance_mi"],
            df["hr_rolling_10min"],
            lw=3,
            color=race.color,
            label=f"{race.name} HR",
            zorder=3,
        )
        ax_ele.plot(
            df["distance_mi"],
            df["elevation_profile_ft"],
            lw=2,
            ls="--",
            alpha=0.8,
            color=race.elevation_color,
            label=f"{race.name} elevation",
            zorder=1,
        )

    canyons = load_gpx_profile(CANYONS_GPX)
    ax_ele.plot(
        canyons["distance_mi"],
        canyons["elevation_profile_ft"],
        lw=2,
        ls="--",
        alpha=0.8,
        color="#7fbf9a",
        label="Canyons 50K elevation",
        zorder=1,
    )

    ax_hr.set_title("50K / 48K HR + Elevation Overlay (Detailed)", fontsize=16)
    ax_hr.set_xlabel("Distance (miles)")
    ax_hr.set_ylabel("Rolling 10-Minute Avg Heart Rate (bpm)")
    ax_hr.set_ylim(110, 180)
    ax_ele.set_ylabel("Elevation (ft)")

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

    fig.savefig(OUT_DIR / "hr_rolling_compare_distance_elevation_v7.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    summaries: list[dict[str, float | str]] = []
    series_by_race: dict[str, pd.DataFrame] = {}

    for race in RACES:
        raw = load_fit_records(race.path)
        distance_series = build_distance_series(raw)
        series_by_race[race.name] = distance_series
        summaries.append(summarize(distance_series, raw, race.name))

    pd.DataFrame(summaries).to_csv(OUT_DIR / "hr_rolling_summary.csv", index=False)
    make_plot(series_by_race)


if __name__ == "__main__":
    main()
