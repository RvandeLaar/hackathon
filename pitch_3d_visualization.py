"""
3D Soccer Player Visualization
Renders players as connected skeletal figures on a 3D pitch.
Data format: parts_df (frame, team, jersey, part_id, part, x, y, z) + ball_df from tf15_loader.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import plotly.graph_objects as go
import pandas as pd
import numpy as np
import polars as pl


# =============================================================================
# 1. LOAD REAL DATA
# =============================================================================

PARTS = {
    1: "left_ear", 2: "nose", 3: "right_ear",
    4: "left_shoulder", 5: "neck", 6: "right_shoulder",
    7: "left_elbow", 8: "right_elbow", 9: "left_wrist", 10: "right_wrist",
    11: "left_hip", 12: "pelvis", 13: "right_hip",
    14: "left_knee", 15: "right_knee",
    16: "left_ankle", 17: "right_ankle",
    18: "left_heel", 19: "left_toe", 20: "right_heel", 21: "right_toe",
}

SKELETON_CONNECTIONS = [
    ("left_ear", "nose"), ("right_ear", "nose"),
    ("nose", "neck"),
    ("neck", "left_shoulder"), ("neck", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
    ("neck", "pelvis"),
    ("pelvis", "left_hip"), ("pelvis", "right_hip"),
    ("left_hip", "left_knee"), ("right_hip", "right_knee"),
    ("left_knee", "left_ankle"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_toe"),
    ("right_ankle", "right_heel"), ("right_heel", "right_toe"),
]


@dataclass(frozen=True)
class MatchMeta:
    framerate: float


def read_tf15_parquet(path: str | Path, framerate: float = 25.0):
    """
    Returns:
      meta:     MatchMeta
      parts_df: frame, t, team, jersey, part_id, x, y, z  (polars DataFrame)
      ball_df:  frame, t, bx, by, bz, bvx, bvy, bvz       (polars DataFrame)
    """
    df = pl.read_parquet(path).slice(0, 1000)
    meta = MatchMeta(framerate=framerate)
    dt = 1.0 / framerate

    ball_df = (
        df
        .filter(pl.col("ball_exists"))
        .select(
            pl.col("frame_number").alias("frame"),
            (pl.col("frame_number") * dt).alias("t"),
            pl.col("ball").struct.field("position_x").alias("bx"),
            pl.col("ball").struct.field("position_y").alias("by"),
            pl.col("ball").struct.field("position_z").alias("bz"),
            pl.col("ball").struct.field("velocity_x").alias("bvx"),
            pl.col("ball").struct.field("velocity_y").alias("bvy"),
            pl.col("ball").struct.field("velocity_z").alias("bvz"),
        )
        .sort("frame")
    )

    parts_df = (
        df
        .select(
            pl.col("frame_number").alias("frame"),
            (pl.col("frame_number") * dt).alias("t"),
            pl.col("skeletons"),
        )
        .explode("skeletons")
        .with_columns(
            pl.col("skeletons").struct.field("team").alias("team"),
            pl.col("skeletons").struct.field("jersey_number").alias("jersey"),
            pl.col("skeletons").struct.field("parts").alias("parts"),
        )
        .drop("skeletons")
        .explode("parts")
        .with_columns(
            pl.col("parts").struct.field("name").alias("part_id"),
            pl.col("parts").struct.field("position_x").alias("x"),
            pl.col("parts").struct.field("position_y").alias("y"),
            pl.col("parts").struct.field("position_z").alias("z"),
        )
        .drop("parts")
        .sort(["frame", "team", "jersey", "part_id"])
    )

    return meta, parts_df, ball_df


def load_real_data(path: str, framerate: float = 25.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load parquet and return (parts_df, ball_df) as pandas DataFrames.
    Frames are grouped into 1-second buckets (framerate frames each) and averaged.
    """
    _, parts_pl, ball_pl = read_tf15_parquet(path, framerate=framerate)

    parts_df = parts_pl.to_pandas()
    parts_df["part"] = parts_df["part_id"].map(PARTS).fillna(parts_df["part_id"].astype(str))
    parts_df["second"] = (parts_df["frame"] // int(framerate)).astype(int)
    parts_df = (
        parts_df
        .groupby(["second", "team", "jersey", "part_id", "part"], as_index=False)
        [["x", "y", "z"]]
        .mean()
        .rename(columns={"second": "frame"})
    )

    ball_df = ball_pl.to_pandas()
    ball_df["second"] = (ball_df["frame"] // int(framerate)).astype(int)
    ball_df = (
        ball_df
        .groupby("second", as_index=False)
        [["bx", "by", "bz"]]
        .mean()
        .rename(columns={"second": "frame"})
    )

    return parts_df, ball_df


# =============================================================================
# 2. DRAW THE 3D PITCH
# =============================================================================

def create_pitch_traces(pitch_length=105, pitch_width=68):
    """Create 3D line traces for a regulation soccer pitch."""
    
    traces = []
    half_l = pitch_length / 2
    half_w = pitch_width / 2

    # Pitch surface
    traces.append(go.Mesh3d(
        x=[-half_l, half_l, half_l, -half_l],
        y=[-half_w, -half_w, half_w, half_w],
        z=[0, 0, 0, 0],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="#2d6a1e",
        opacity=0.6,
        hoverinfo="skip",
    ))

    def pitch_line(xs, ys, z=0.01):
        return go.Scatter3d(
            x=xs, y=ys, z=[z] * len(xs),
            mode="lines",
            line=dict(color="white", width=3),
            hoverinfo="skip",
            showlegend=False,
        )

    # Outer boundary
    traces.append(pitch_line(
        [-half_l, half_l, half_l, -half_l, -half_l],
        [-half_w, -half_w, half_w, half_w, -half_w],
    ))

    # Halfway line
    traces.append(pitch_line([0, 0], [-half_w, half_w]))

    # Center circle
    theta = np.linspace(0, 2 * np.pi, 60)
    traces.append(pitch_line(
        (9.15 * np.cos(theta)).tolist(),
        (9.15 * np.sin(theta)).tolist(),
    ))

    # Penalty areas (16.5m x 40.3m)
    for side in [-1, 1]:
        px = side * half_l
        bx = side * (half_l - 16.5)
        traces.append(pitch_line(
            [px, bx, bx, px],
            [-20.15, -20.15, 20.15, 20.15],
        ))
        # Goal area (5.5m x 18.3m)
        gx = side * (half_l - 5.5)
        traces.append(pitch_line(
            [px, gx, gx, px],
            [-9.15, -9.15, 9.15, 9.15],
        ))
        # Goal (7.32m wide, 2.44m tall)
        gw = 3.66
        gh = 2.44
        traces.append(go.Scatter3d(
            x=[px, px, px, px, px],
            y=[-gw, gw, gw, -gw, -gw],
            z=[0, 0, gh, gh, 0],
            mode="lines",
            line=dict(color="white", width=5),
            hoverinfo="skip",
            showlegend=False,
        ))

    return traces


# =============================================================================
# 3. DRAW PLAYERS AS 3D SKELETONS
# =============================================================================

def create_player_traces(parts_df, ball_df, skeleton_connections, frame=1):
    """Build skeleton line traces and joint markers for one frame."""

    traces = []
    frame_parts = parts_df[parts_df["frame"] == frame]

    # Team colors: keyed by integer team id
    team_palette = ["#D2122E", "#1E90FF", "#00CC66", "#FF8800"]

    team_ids = sorted(parts_df["team"].unique())
    team_colors = {tid: team_palette[i % len(team_palette)] for i, tid in enumerate(team_ids)}

    # Draw each player (unique team+jersey combination)
    for (team, jersey), pdata in frame_parts.groupby(["team", "jersey"]):
        color = team_colors.get(team, "gray")
        pid = f"T{team}#{jersey}"

        # Build a lookup: part_name -> (x, y, z)
        parts = {row["part"]: (row["x"], row["y"], row["z"]) for _, row in pdata.iterrows()}

        # Skeleton bones
        for bp_from, bp_to in skeleton_connections:
            if bp_from in parts and bp_to in parts:
                p1, p2 = parts[bp_from], parts[bp_to]
                traces.append(go.Scatter3d(
                    x=[p1[0], p2[0]],
                    y=[p1[1], p2[1]],
                    z=[p1[2], p2[2]],
                    mode="lines",
                    line=dict(color=color, width=5),
                    hoverinfo="skip",
                    showlegend=False,
                ))

        # Joint markers
        xs = [v[0] for v in parts.values()]
        ys = [v[1] for v in parts.values()]
        zs = [v[2] for v in parts.values()]
        labels = list(parts.keys())

        traces.append(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="markers",
            marker=dict(size=3, color=color),
            text=[f"{pid}<br>{bp}" for bp in labels],
            hoverinfo="text",
            showlegend=False,
        ))

        # Player label at nose (highest reliable head point)
        label_part = next((p for p in ["nose", "neck", "pelvis"] if p in parts), None)
        if label_part:
            lx, ly, lz = parts[label_part]
            traces.append(go.Scatter3d(
                x=[lx], y=[ly], z=[lz + 0.2],
                mode="text",
                text=[str(jersey)],
                textfont=dict(size=10, color=color),
                hoverinfo="skip",
                showlegend=False,
            ))

    # Ball
    if ball_df is not None and not ball_df.empty:
        frame_ball = ball_df[ball_df["frame"] == frame]
        if not frame_ball.empty:
            b = frame_ball.iloc[0]
            traces.append(go.Scatter3d(
                x=[b["bx"]], y=[b["by"]], z=[b["bz"]],
                mode="markers",
                marker=dict(size=6, color="#FFD700", symbol="diamond",
                            line=dict(width=1, color="black")),
                text=["Ball"],
                hoverinfo="text",
                showlegend=False,
            ))

    return traces


# =============================================================================
# 4. BUILD THE ANIMATED FIGURE WITH FRAME SLIDER
# =============================================================================

def build_figure(parts_df, ball_df, skeleton_connections):
    """Assemble pitch + players with a frame slider."""

    frames_list = sorted(parts_df["frame"].unique())
    pitch_traces = create_pitch_traces()
    initial_player_traces = create_player_traces(parts_df, ball_df, skeleton_connections, frame=frames_list[0])

    fig = go.Figure(
        data=pitch_traces + initial_player_traces,
    )

    # Animation frames
    anim_frames = []
    for f in frames_list:
        player_traces = create_player_traces(parts_df, ball_df, skeleton_connections, frame=f)
        anim_frames.append(go.Frame(
            data=pitch_traces + player_traces,
            name=str(f),
        ))
    fig.frames = anim_frames

    # Slider
    sliders = [dict(
        active=0,
        currentvalue=dict(prefix="Frame: "),
        pad=dict(t=30),
        steps=[
            dict(args=[[str(f)], dict(frame=dict(duration=500, redraw=True), mode="immediate")],
                 label=str(f), method="animate")
            for f in frames_list
        ],
    )]

    # Play / Pause buttons
    updatemenus = [dict(
        type="buttons",
        showactive=False,
        x=0.05, y=0.02,
        buttons=[
            dict(label="▶ Play", method="animate",
                 args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=True)]),
            dict(label="⏸ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
        ],
    )]

    fig.update_layout(
        title=dict(text="3D Match Visualization", font=dict(size=20)),
        scene=dict(
            xaxis=dict(title="X (m)", range=[-55, 55], backgroundcolor="#1a1a2e"),
            yaxis=dict(title="Y (m)", range=[-37, 37], backgroundcolor="#1a1a2e"),
            zaxis=dict(title="Z (m)", range=[0, 3], backgroundcolor="#1a1a2e"),
            aspectmode="manual",
            aspectratio=dict(x=2, y=1.3, z=0.3),
            camera=dict(
                eye=dict(x=0.8, y=-1.5, z=0.8),
                up=dict(x=0, y=0, z=1),
            ),
        ),
        sliders=sliders,
        updatemenus=updatemenus,
        paper_bgcolor="#0f0f1a",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=40, b=0),
        width=1200,
        height=700,
    )

    return fig


# =============================================================================
# 5. RUN
# =============================================================================

if __name__ == "__main__":
    DATA_PATH = "anonymized-limbtracking.parquet"

    parts_df, ball_df = load_real_data(DATA_PATH)

    print(f"Loaded {len(parts_df)} body-part rows across {parts_df['frame'].nunique()} frames")
    print(f"Teams: {sorted(parts_df['team'].unique())}")
    print(f"Players per team: {parts_df.groupby('team')['jersey'].nunique().to_dict()}")
    print(f"Ball frames: {len(ball_df)}")
    print(parts_df.head(5))

    fig = build_figure(parts_df, ball_df, SKELETON_CONNECTIONS)
    fig.write_html("pitch_3d.html", auto_open=True)
    print("\nSaved to pitch_3d.html")

    # In a notebook:
    # fig.show()
