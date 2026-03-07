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
from scipy.signal import savgol_filter
from importlib import reload
import injury_detection; reload(injury_detection)
from injury_detection import InjuryDetector, DetectorConfig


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
    df = pl.read_parquet(path).slice(0, 300)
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


def compute_kinematics(parts_df: pd.DataFrame, dt: float = 1.0) -> pd.DataFrame:
    """
    Compute speed and acceleration magnitude from pelvis positions using Savitzky-Golay.
    dt = time between frames (seconds). Result is merged onto all rows by (frame, team, jersey).
    """
    pelvis = parts_df[parts_df["part"] == "pelvis"].copy().sort_values(["team", "jersey", "frame"])
    records = []

    for _, grp in pelvis.groupby(["team", "jersey"]):
        grp = grp.sort_values("frame").reset_index(drop=True)
        n = len(grp)

        if n < 5:
            grp["speed"] = np.nan
            grp["accel"] = np.nan
        else:
            window = min(7, n) if min(7, n) % 2 == 1 else min(7, n) - 1
            poly = min(3, window - 1)
            xyz = grp[["x", "y", "z"]].values

            vel = savgol_filter(xyz, window, poly, deriv=1, delta=dt, axis=0)
            acc = savgol_filter(xyz, window, poly, deriv=2, delta=dt, axis=0)

            grp["speed"] = np.linalg.norm(vel, axis=1)
            grp["accel"] = np.linalg.norm(acc, axis=1)

        records.append(grp[["frame", "team", "jersey", "speed", "accel"]])

    kinematics = pd.concat(records, ignore_index=True)
    return parts_df.merge(kinematics, on=["frame", "team", "jersey"], how="left")


def load_real_data(path: str, framerate: float = 25.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load parquet and return (parts_df, ball_df) as pandas DataFrames.
    Frames are grouped into 1-second buckets (framerate frames each) and averaged.
    """
    _, parts_pl, ball_pl = read_tf15_parquet(path, framerate=framerate)

    parts_df = parts_pl.to_pandas()
    parts_df["part"] = parts_df["part_id"].map(PARTS).fillna(parts_df["part_id"].astype(str))

    annotated_df = InjuryDetector(DetectorConfig(framerate=framerate)).analyze(parts_df)
    parts_df = compute_kinematics(annotated_df, dt=1.0 / framerate)

    ball_df = ball_pl.to_pandas()

    return parts_df, ball_df


# =============================================================================
# 2. DRAW THE 3D PITCH
# =============================================================================

def create_pitch_traces(pitch_length=105, pitch_width=68):
    """Create 3D line traces for a regulation soccer pitch."""

    traces = []
    half_l = pitch_length / 2
    half_w = pitch_width / 2

    # --- Tribune (stadium stands) ---
    t_gap   = 3    # gap between pitch line and tribune inner edge (m)
    t_depth = 18   # tribune horizontal depth (m)
    t_height = 14  # tribune top height (m)
    n_rows  = 7    # number of visible seating row lines
    t_color = "#1a1a3e"   # dark navy seats
    row_color = "#22224e"
    apron_color = "#3a3228"  # concrete/track apron

    rng = np.random.default_rng(42)
    crowd_colors = ["#FF3333", "#3366FF", "#FFFFFF", "#FFAA00",
                    "#FF66CC", "#33CCFF", "#FFFF33", "#66FF66"]

    def crowd_on_slope(n, along_min, along_max, inner, depth, height, side, axis):
        """Generate crowd dot positions on a sloped tribune surface."""
        frac = rng.uniform(0.04, 0.96, n)
        along = rng.uniform(along_min, along_max, n)
        perp = inner + side * frac * depth
        z = frac * height + 0.35  # slightly above surface (person height)
        colors = rng.choice(crowd_colors, n).tolist()
        if axis == "y":   # long sides: vary in x, slope in y
            return along.tolist(), perp.tolist(), z.tolist(), colors
        else:             # short sides: slope in x, vary in y
            return perp.tolist(), along.tolist(), z.tolist(), colors

    for sy in [-1, 1]:
        yi = sy * (half_w + t_gap)           # inner bottom edge
        yo = sy * (half_w + t_gap + t_depth) # outer top edge

        # Apron (flat strip between pitch and tribune)
        traces.append(go.Mesh3d(
            x=[-half_l, half_l, half_l, -half_l],
            y=[sy * half_w, sy * half_w, yi, yi],
            z=[0, 0, 0, 0],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color=apron_color, opacity=1.0,
            hoverinfo="skip", showlegend=False,
        ))
        # Tribune slope surface
        traces.append(go.Mesh3d(
            x=[-half_l, half_l, half_l, -half_l],
            y=[yi, yi, yo, yo],
            z=[0, 0, t_height, t_height],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color=t_color, opacity=1.0,
            hoverinfo="skip", showlegend=False,
        ))
        # Seating row lines
        for r in range(1, n_rows + 1):
            frac = r / (n_rows + 1)
            yr = yi + sy * frac * t_depth
            zr = frac * t_height
            traces.append(go.Scatter3d(
                x=[-half_l, half_l], y=[yr, yr], z=[zr, zr],
                mode="lines", line=dict(color=row_color, width=2),
                hoverinfo="skip", showlegend=False,
            ))
        # Crowd
        cx, cy, cz, cc = crowd_on_slope(
            500, -half_l * 0.97, half_l * 0.97, yi, t_depth, t_height, sy, "y"
        )
        traces.append(go.Scatter3d(
            x=cx, y=cy, z=cz, mode="markers",
            marker=dict(size=2, color=cc),
            hoverinfo="skip", showlegend=False,
        ))

    for sx in [-1, 1]:
        xi = sx * (half_l + t_gap)
        xo = sx * (half_l + t_gap + t_depth)

        # Apron
        traces.append(go.Mesh3d(
            x=[sx * half_l, xi, xi, sx * half_l],
            y=[-half_w, -half_w, half_w, half_w],
            z=[0, 0, 0, 0],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color=apron_color, opacity=1.0,
            hoverinfo="skip", showlegend=False,
        ))
        # Tribune slope surface (inner edge at z=0, outer edge at z=t_height)
        traces.append(go.Mesh3d(
            x=[xi, xi, xo, xo],
            y=[-half_w, half_w, half_w, -half_w],
            z=[0, 0, t_height, t_height],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color=t_color, opacity=1.0,
            hoverinfo="skip", showlegend=False,
        ))
        # Seating row lines
        for r in range(1, n_rows + 1):
            frac = r / (n_rows + 1)
            xr = xi + sx * frac * t_depth
            zr = frac * t_height
            traces.append(go.Scatter3d(
                x=[xr, xr], y=[-half_w, half_w], z=[zr, zr],
                mode="lines", line=dict(color=row_color, width=2),
                hoverinfo="skip", showlegend=False,
            ))
        # Crowd
        cx, cy, cz, cc = crowd_on_slope(
            300, -half_w * 0.97, half_w * 0.97, xi, t_depth, t_height, sx, "x"
        )
        traces.append(go.Scatter3d(
            x=cx, y=cy, z=cz, mode="markers",
            marker=dict(size=2, color=cc),
            hoverinfo="skip", showlegend=False,
        ))

    # --- Striped grass (alternating dark/light green mowing stripes) ---
    n_stripes = 20
    stripe_w = pitch_length / n_stripes
    colors = ["#2d6a1e", "#3d8a28"]
    for i in range(n_stripes):
        x0 = -half_l + i * stripe_w
        x1 = x0 + stripe_w
        traces.append(go.Mesh3d(
            x=[x0, x1, x1, x0],
            y=[-half_w, -half_w, half_w, half_w],
            z=[0, 0, 0, 0],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color=colors[i % 2],
            opacity=0.95,
            hoverinfo="skip",
            showlegend=False,
        ))

    def pitch_line(xs, ys, z=0.02, width=3):
        return go.Scatter3d(
            x=xs, y=ys, z=[z] * len(xs),
            mode="lines",
            line=dict(color="white", width=width),
            hoverinfo="skip",
            showlegend=False,
        )

    def spot(x, y, size=5):
        return go.Scatter3d(
            x=[x], y=[y], z=[0.02],
            mode="markers",
            marker=dict(size=size, color="white"),
            hoverinfo="skip",
            showlegend=False,
        )

    # Outer boundary
    traces.append(pitch_line(
        [-half_l, half_l, half_l, -half_l, -half_l],
        [-half_w, -half_w, half_w, half_w, -half_w],
        width=4,
    ))

    # Halfway line
    traces.append(pitch_line([0, 0], [-half_w, half_w]))

    # Center circle (r=9.15m)
    theta = np.linspace(0, 2 * np.pi, 80)
    traces.append(pitch_line(
        (9.15 * np.cos(theta)).tolist(),
        (9.15 * np.sin(theta)).tolist(),
    ))

    # Center spot
    traces.append(spot(0, 0))

    # Corner arcs (r=1m, quarter circles)
    for cx, cy, t0, t1 in [
        (-half_l, -half_w,  0,         np.pi / 2),
        ( half_l, -half_w,  np.pi / 2, np.pi),
        ( half_l,  half_w,  np.pi,     3 * np.pi / 2),
        (-half_l,  half_w,  3 * np.pi / 2, 2 * np.pi),
    ]:
        arc = np.linspace(t0, t1, 20)
        traces.append(pitch_line(
            (cx + np.cos(arc)).tolist(),
            (cy + np.sin(arc)).tolist(),
        ))

    for side in [-1, 1]:
        px = side * half_l
        penalty_x = side * (half_l - 11)  # penalty spot

        # Penalty area (16.5m deep, 40.3m wide)
        bx = side * (half_l - 16.5)
        traces.append(pitch_line([px, bx, bx, px], [-20.15, -20.15, 20.15, 20.15]))

        # Goal area (5.5m deep, 18.3m wide)
        gx = side * (half_l - 5.5)
        traces.append(pitch_line([px, gx, gx, px], [-9.15, -9.15, 9.15, 9.15]))

        # Penalty spot
        traces.append(spot(penalty_x, 0))

        # Penalty arc (r=9.15m centered on penalty spot, only outside penalty area)
        arc_theta = np.linspace(0, 2 * np.pi, 200)
        ax = penalty_x + 9.15 * np.cos(arc_theta)
        ay = 9.15 * np.sin(arc_theta)
        # Keep only points outside the penalty box
        outside = side * ax < side * bx  # beyond the penalty area line
        # Build segments (split where mask changes to avoid connecting gaps)
        mask = outside
        xs_arc, ys_arc = [], []
        for j in range(len(arc_theta)):
            if mask[j]:
                xs_arc.append(float(ax[j]))
                ys_arc.append(float(ay[j]))
            else:
                if xs_arc:
                    traces.append(pitch_line(xs_arc, ys_arc))
                    xs_arc, ys_arc = [], []
        if xs_arc:
            traces.append(pitch_line(xs_arc, ys_arc))

        # 3D Goal — full frame with depth (2.44m into pitch)
        gw = 3.66   # half-width
        gh = 2.44   # height
        gd = side * (-2.44)  # depth direction (into pitch)
        # 8 corners of goal box: front (on goal line) and back
        # Front: fl=front-left, fr=front-right (at pitch goal line)
        # Back:  bl, br
        fl = [px, -gw, 0]
        fr = [px,  gw, 0]
        fl_t = [px, -gw, gh]
        fr_t = [px,  gw, gh]
        bl = [px + gd, -gw, 0]
        br = [px + gd,  gw, 0]
        bl_t = [px + gd, -gw, gh]
        br_t = [px + gd,  gw, gh]

        def goal_edge(p1, p2):
            return go.Scatter3d(
                x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
                mode="lines",
                line=dict(color="white", width=5),
                hoverinfo="skip",
                showlegend=False,
            )

        # Front frame
        traces.append(goal_edge(fl, fr))       # bottom crossbar front
        traces.append(goal_edge(fl, fl_t))     # left post front
        traces.append(goal_edge(fr, fr_t))     # right post front
        traces.append(goal_edge(fl_t, fr_t))   # top crossbar
        # Back frame
        traces.append(goal_edge(bl, br))
        traces.append(goal_edge(bl, bl_t))
        traces.append(goal_edge(br, br_t))
        traces.append(goal_edge(bl_t, br_t))
        # Side connections
        traces.append(goal_edge(fl, bl))
        traces.append(goal_edge(fr, br))
        traces.append(goal_edge(fl_t, bl_t))
        traces.append(goal_edge(fr_t, br_t))

    return traces


# =============================================================================
# 3. DRAW PLAYERS AS 3D SKELETONS
# =============================================================================

def create_player_traces(parts_df, ball_df, skeleton_connections, frame=1):
    """Build skeleton line traces and joint markers for one frame."""

    traces = []
    frame_parts = parts_df[parts_df["frame"] == frame]

    # Team colors: keyed by integer team id
    team_palette = ["#ADD010", "#1E90FF", "#00CC66", "#FF8800"]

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
# 4. PLAYER TABLE
# =============================================================================

def create_table_trace(parts_df, ball_df, frame):
    """Table showing pelvis x, y, z per player + ball position for a given frame."""
    team_palette = ["#ADD010", "#1E90FF", "#00CC66", "#FF8800"]
    team_ids = sorted(parts_df["team"].unique())
    team_colors = {tid: team_palette[i % len(team_palette)] for i, tid in enumerate(team_ids)}

    frame_pelvis = (
        parts_df[(parts_df["frame"] == frame) & (parts_df["part"] == "pelvis")]
        .sort_values(["team", "jersey"])
    )

    def fmt(series):
        return [f"{float(v):.2f}" for v in series]

    teams = frame_pelvis["team"].tolist()
    jerseys = frame_pelvis["jersey"].tolist()
    xs = fmt(frame_pelvis["x"])
    ys = fmt(frame_pelvis["y"])
    zs = fmt(frame_pelvis["z"])
    speeds = fmt(frame_pelvis["speed"]) if "speed" in frame_pelvis.columns else ["-"] * len(teams)
    accels = fmt(frame_pelvis["accel"]) if "accel" in frame_pelvis.columns else ["-"] * len(teams)
    risks_raw = frame_pelvis["risk"].tolist() if "risk" in frame_pelvis.columns else [0] * len(teams)
    injury_labels = (
        [", ".join(v) if v else "-" for v in frame_pelvis["injury_type"].tolist()]
        if "injury_type" in frame_pelvis.columns
        else ["-"] * len(teams)
    )
    row_colors = [
        "#8B0000" if r == 1 else team_colors.get(t, "gray")
        for t, r in zip(teams, risks_raw)
    ]

    # Append ball row
    if ball_df is not None and not ball_df.empty:
        frame_ball = ball_df[ball_df["frame"] == frame]
        if not frame_ball.empty:
            b = frame_ball.iloc[0]
            teams.append("Ball")
            jerseys.append("-")
            xs.append(f"{float(b['bx']):.2f}")
            ys.append(f"{float(b['by']):.2f}")
            zs.append(f"{float(b['bz']):.2f}")
            speeds.append("-")
            accels.append("-")
            injury_labels.append("-")
            row_colors.append("#FFD700")

    return go.Table(
        domain=dict(x=[0.70, 1.0], y=[0.0, 1.0]),
        header=dict(
            values=["Team", "Jersey", "X (m)", "Y (m)", "Z (m)", "Speed (m/s)", "Accel (m/s²)", "Injury Risk"],
            fill_color="#1a1a2e",
            font=dict(color="white", size=11),
            align="center",
            line_color="#333",
        ),
        cells=dict(
            values=[teams, jerseys, xs, ys, zs, speeds, accels, injury_labels],
            fill_color=[row_colors],
            font=dict(color="white", size=10),
            align="center",
            line_color="#333",
        ),
    )


# =============================================================================
# 5. BUILD THE ANIMATED FIGURE WITH FRAME SLIDER
# =============================================================================

def build_figure(parts_df, ball_df, skeleton_connections):
    """Assemble pitch + players with a frame slider."""

    frames_list = sorted(parts_df["frame"].unique())
    pitch_traces = create_pitch_traces()
    n_pitch = len(pitch_traces)

    # Pre-compute player + table traces for every frame
    all_player_traces = {f: create_player_traces(parts_df, ball_df, skeleton_connections, frame=f) for f in frames_list}
    all_table_traces  = {f: create_table_trace(parts_df, ball_df, frame=f) for f in frames_list}

    # Pad player traces to a fixed length so the table always sits at the same index
    max_player = max(len(t) for t in all_player_traces.values())
    empty_trace = go.Scatter3d(x=[], y=[], z=[], mode="markers", hoverinfo="skip", showlegend=False)

    def pad(traces):
        return traces + [empty_trace] * (max_player - len(traces))

    # Fixed indices: player traces occupy [n_pitch, n_pitch+max_player), table at n_pitch+max_player
    player_indices = list(range(n_pitch, n_pitch + max_player))
    table_index    = n_pitch + max_player

    first = frames_list[0]
    fig = go.Figure(
        data=pitch_traces + pad(all_player_traces[first]) + [all_table_traces[first]],
    )

    # Animation frames — only update player + table slots, pitch stays untouched
    anim_frames = []
    for f in frames_list:
        anim_frames.append(go.Frame(
            data=pad(all_player_traces[f]) + [all_table_traces[f]],
            traces=player_indices + [table_index],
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
            domain=dict(x=[0.0, 0.68], y=[0.0, 1.0]),
            xaxis=dict(title="X (m)", range=[-76, 76], backgroundcolor="#0a0a1a"),
            yaxis=dict(title="Y (m)", range=[-58, 58], backgroundcolor="#0a0a1a"),
            zaxis=dict(title="Z (m)", range=[0, 16], backgroundcolor="#0a0a1a"),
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
        width=1400,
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
