"""
tf15_loader.py
--------------
Load a TF15 Parquet file into two tidy DataFrames:
  - parts_df: one row per (frame, player, body part), positions in meters
  - ball_df:  one row per frame, ball position (m) and velocity (m/s)

Usage:
    from scripts.tf15_loader import load_tf15
    meta, parts_df, ball_df = load_tf15("data/raw/match.parquet")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PARTS = {
    1: "left_ear",
    2: "nose",
    3: "right_ear",
    4: "left_shoulder",
    5: "neck",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "pelvis",
    13: "right_hip",
    14: "left_knee",
    15: "right_knee",
    16: "left_ankle",
    17: "right_ankle",
    18: "left_heel",
    19: "left_toe",
    20: "right_heel",
    21: "right_toe",
}


@dataclass(frozen=True)
class MatchMeta:
    framerate: float
    path: str

    @property
    def dt(self) -> float:
        return 1.0 / self.framerate


def load_tf15(path: str | Path) -> Tuple[MatchMeta, pd.DataFrame, pd.DataFrame]:
    """
    Parse a TF15 Parquet file.

    Returns
    -------
    meta      : MatchMeta with framerate and source path
    parts_df  : columns [frame, t, team, jersey, part_id, part, x, y, z]
                positions in meters
    ball_df   : columns [frame, t, bx, by, bz, bvx, bvy, bvz]
                positions in meters, velocities in m/s
    """
    path = str(path)
    table = pq.read_table(path)
    frames = table.to_pylist()

    if not frames:
        raise ValueError(f"No frames found in {path}")

    # --- Framerate ---
    first = frames[0]
    framerate = (
        first.get("framerate")
        or first.get("header", {}).get("framerate")
    )
    if framerate is None:
        raise ValueError(
            "Could not find 'framerate' in parquet. "
            "Inspect schema with: import pyarrow.parquet as pq; print(pq.read_schema(path))"
        )

    meta = MatchMeta(framerate=float(framerate), path=path)
    dt = meta.dt

    part_rows: List[Dict[str, Any]] = []
    ball_rows: List[Dict[str, Any]] = []

    for fr in frames:
        frame_number = int(
            fr.get("frame_number")
            or fr.get("frame")
            or fr.get("framecount")
            or 0
        )
        t = frame_number * dt

        # --- Ball ---
        if int(fr.get("ball_exists", 0)) and fr.get("ball") is not None:
            b = fr["ball"]
            ball_rows.append({
                "frame": frame_number,
                "t": t,
                "bx":  0.01 * float(b["position_x"]),
                "by":  0.01 * float(b["position_y"]),
                "bz":  0.01 * float(b["position_z"]),
                "bvx": float(b.get("velocity_x", np.nan)),
                "bvy": float(b.get("velocity_y", np.nan)),
                "bvz": float(b.get("velocity_z", np.nan)),
            })

        # --- Skeletons ---
        for sk in fr.get("skeletons", []) or []:
            jersey = int(sk.get("jersey_number", -1))
            team   = int(sk.get("team", -1))
            for part in sk.get("parts", []) or []:
                part_id = int(part.get("name"))
                part_rows.append({
                    "frame":  frame_number,
                    "t":      t,
                    "team":   team,
                    "jersey": jersey,
                    "part_id": part_id,
                    "part":   PARTS.get(part_id, f"part_{part_id}"),
                    "x": 0.01 * float(part["position_x"]),
                    "y": 0.01 * float(part["position_y"]),
                    "z": 0.01 * float(part["position_z"]),
                })

    parts_df = (
        pd.DataFrame(part_rows)
        .sort_values(["frame", "team", "jersey", "part_id"])
        .reset_index(drop=True)
    )
    ball_df = (
        pd.DataFrame(ball_rows)
        .sort_values("frame")
        .reset_index(drop=True)
    )

    print(f"Loaded: {Path(path).name}")
    print(f"  Framerate : {meta.framerate} Hz  (dt = {dt:.4f} s)")
    print(f"  Frames    : {parts_df['frame'].nunique()}")
    print(f"  Players   : {parts_df[['team','jersey']].drop_duplicates().shape[0]}")
    print(f"  Ball rows : {len(ball_df)}")

    return meta, parts_df, ball_df


def inspect_schema(path: str | Path) -> None:
    """Print parquet schema — useful if field names differ from TF15 spec."""
    schema = pq.read_schema(str(path))
    print(schema)


def list_players(parts_df: pd.DataFrame) -> pd.DataFrame:
    """Return unique (team, jersey) pairs with frame count."""
    return (
        parts_df.groupby(["team", "jersey"])["frame"]
        .nunique()
        .reset_index()
        .rename(columns={"frame": "n_frames"})
        .sort_values(["team", "jersey"])
    )
