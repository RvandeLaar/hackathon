"""
kinematics.py
-------------
Core kinematics primitives for TF15 skeleton data.
All functions operate on numpy arrays (meters, seconds).

Levels:
  Level 0 — speed, acceleration, sprint metrics, ball contact detection
  Level 1 — angles from vectors (dot product), no rotation matrices
  Level 2 — segment frames (rotation matrices R), local coordinates
  Level 3 — angular velocity (ω) from R(t)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from scripts.tf15_loader import PARTS


# ============================================================
# Helpers
# ============================================================

def norm(v: np.ndarray, axis: int = -1) -> np.ndarray:
    """Vector magnitude along axis."""
    return np.linalg.norm(v, axis=axis)


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise unit vectors. Shape (..., 3)."""
    return v / (norm(v, axis=-1)[..., None] + eps)


# ============================================================
# Extraction helpers
# ============================================================

def get_part(parts_df: pd.DataFrame, team: int, jersey: int, part_id: int) -> pd.DataFrame:
    """Return frames for one (team, jersey, part_id) sorted by frame."""
    mask = (
        (parts_df["team"] == team) &
        (parts_df["jersey"] == jersey) &
        (parts_df["part_id"] == part_id)
    )
    return parts_df[mask].sort_values("frame").reset_index(drop=True)


def xyz(df: pd.DataFrame) -> np.ndarray:
    """Extract (N, 3) position array from a parts_df slice."""
    return df[["x", "y", "z"]].to_numpy(dtype=float)


def get_pelvis(parts_df: pd.DataFrame, team: int, jersey: int) -> np.ndarray:
    """Pelvis (part 12) as (N, 3) array — standard player position proxy."""
    return xyz(get_part(parts_df, team, jersey, part_id=12))


# ============================================================
# Level 0 — Smoothing and derivatives
# ============================================================

def smooth_pos_vel_acc(
    pos: np.ndarray,
    fs: float,
    window_s: float = 0.25,
    poly: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Savitzky-Golay smooth + differentiate.

    Parameters
    ----------
    pos      : (N, 3) position array in meters
    fs       : sampling frequency in Hz
    window_s : filter window in seconds (default 0.25 s)
    poly     : polynomial order (default 3)

    Returns
    -------
    pos_s, vel, acc  each (N, 3)
    """
    dt = 1.0 / fs
    w = max(5, int(round(window_s * fs)))
    if w % 2 == 0:
        w += 1

    kwargs = dict(window_length=w, polyorder=poly, delta=dt, axis=0, mode="interp")
    pos_s = savgol_filter(pos, deriv=0, **kwargs)
    vel   = savgol_filter(pos, deriv=1, **kwargs)
    acc   = savgol_filter(pos, deriv=2, **kwargs)
    return pos_s, vel, acc


def speed_series(vel: np.ndarray) -> np.ndarray:
    """Scalar speed from 3D velocity. Shape (N,)."""
    return norm(vel, axis=1)


def sprint_metrics(vel: np.ndarray, acc: np.ndarray) -> dict:
    """Summary sprint metrics for one player/segment."""
    speed   = speed_series(vel)
    acc_mag = norm(acc, axis=1)
    # Tangential deceleration (negative = braking)
    tang_acc = np.sum(acc * normalize(vel), axis=1)
    return {
        "max_speed_mps":   float(np.nanmax(speed)),
        "mean_speed_mps":  float(np.nanmean(speed)),
        "max_acc_mps2":    float(np.nanmax(acc_mag)),
        "max_dec_mps2":    float(np.nanmin(tang_acc)),
        "dist_total_m":    float(np.nansum(speed) / (speed.shape[0] / (speed.shape[0] / speed.shape[0]))),
    }


def total_distance(vel: np.ndarray, fs: float) -> float:
    """Total distance covered (m) from velocity time series."""
    return float(np.nansum(speed_series(vel)) / fs)


# ============================================================
# Level 0 — Ball contact detection
# ============================================================

def detect_ball_contacts(
    parts_df: pd.DataFrame,
    ball_df: pd.DataFrame,
    team: int,
    jersey: int,
    foot_part_ids: tuple[int, int] = (17, 21),  # right_ankle, right_toe
    dist_thresh_m: float = 0.35,
    min_gap_frames: int = 15,
) -> pd.DataFrame:
    """
    Detect candidate ball contact frames:
    local minima in ball-to-foot distance below dist_thresh_m.

    Returns DataFrame with columns [frame, t, dist_m, foot_part].
    """
    contacts = []
    for pid in foot_part_ids:
        foot_df = get_part(parts_df, team, jersey, pid)
        merged = foot_df.merge(ball_df[["frame", "bx", "by", "bz"]], on="frame", how="inner")
        if merged.empty:
            continue
        d = norm(
            merged[["x", "y", "z"]].values - merged[["bx", "by", "bz"]].values,
            axis=1,
        )
        merged["dist_m"] = d
        merged["foot_part"] = PARTS.get(pid, str(pid))
        candidates = merged[d < dist_thresh_m].copy()
        contacts.append(candidates[["frame", "t", "dist_m", "foot_part"]])

    if not contacts:
        return pd.DataFrame(columns=["frame", "t", "dist_m", "foot_part"])

    result = (
        pd.concat(contacts)
        .sort_values("frame")
        .drop_duplicates("frame")
        .reset_index(drop=True)
    )
    # Remove frames that are too close together (same contact)
    keep = [True] * len(result)
    last = -min_gap_frames
    for i, row in result.iterrows():
        if row["frame"] - last < min_gap_frames:
            keep[i] = False
        else:
            last = row["frame"]
    return result[keep].reset_index(drop=True)


# ============================================================
# Level 1 — Angles from vectors
# ============================================================

def angle_between(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Angle between corresponding rows of u and v. Shape (N,) in radians.
    Safe: clips cosine to [-1, 1] to avoid arccos domain errors.
    """
    uu = normalize(u)
    vv = normalize(v)
    cos_ang = np.clip(np.sum(uu * vv, axis=1), -1.0, 1.0)
    return np.arccos(cos_ang)


def knee_angle(
    parts_df: pd.DataFrame,
    team: int,
    jersey: int,
    side: str = "right",
) -> np.ndarray:
    """
    Knee flexion angle (radians) as a time series.
    0 rad = fully extended, ~pi/2 = 90 degrees bent.
    """
    hip_id   = 13 if side == "right" else 11
    knee_id  = 15 if side == "right" else 14
    ankle_id = 17 if side == "right" else 16

    hip   = xyz(get_part(parts_df, team, jersey, hip_id))
    knee  = xyz(get_part(parts_df, team, jersey, knee_id))
    ankle = xyz(get_part(parts_df, team, jersey, ankle_id))

    n = min(len(hip), len(knee), len(ankle))
    return angle_between(hip[:n] - knee[:n], ankle[:n] - knee[:n])


def head_to_ball_angle(
    parts_df: pd.DataFrame,
    ball_df: pd.DataFrame,
    team: int,
    jersey: int,
) -> pd.Series:
    """
    Angle between player's head forward direction (nose - midpoint_ears)
    and the vector from head to ball.
    Returns pandas Series indexed by frame.
    """
    nose  = get_part(parts_df, team, jersey, 2)
    lear  = get_part(parts_df, team, jersey, 1)
    rear  = get_part(parts_df, team, jersey, 3)

    shared = nose.merge(lear[["frame", "x", "y", "z"]], on="frame", suffixes=("", "_l"))
    shared = shared.merge(rear[["frame", "x", "y", "z"]], on="frame", suffixes=("", "_r"))
    shared = shared.merge(ball_df[["frame", "bx", "by", "bz"]], on="frame")

    nose_xyz = shared[["x", "y", "z"]].values
    mid_ears = (shared[["x_l", "y_l", "z_l"]].values + shared[["x_r", "y_r", "z_r"]].values) / 2.0
    ball_xyz = shared[["bx", "by", "bz"]].values

    head_fwd = nose_xyz - mid_ears
    head_to_ball = ball_xyz - mid_ears

    angles = angle_between(head_fwd, head_to_ball)
    return pd.Series(angles, index=shared["frame"].values, name="head_to_ball_rad")


def body_orientation_yaw(
    parts_df: pd.DataFrame,
    team: int,
    jersey: int,
) -> pd.Series:
    """
    Pelvis facing direction projected onto XY plane (yaw angle, radians).
    Derived from right_hip - left_hip vector.
    Returns Series indexed by frame.
    """
    lhip = get_part(parts_df, team, jersey, 11)
    rhip = get_part(parts_df, team, jersey, 13)
    merged = lhip.merge(rhip[["frame", "x", "y", "z"]], on="frame", suffixes=("_l", "_r"))

    dx = merged["x_r"].values - merged["x_l"].values
    dy = merged["y_r"].values - merged["y_l"].values
    yaw = np.arctan2(dy, dx)
    return pd.Series(yaw, index=merged["frame"].values, name="pelvis_yaw_rad")


# ============================================================
# Level 2 — Segment frames (rotation matrices)
# ============================================================

def build_segment_frame(
    origin: np.ndarray,
    lateral: np.ndarray,
    up: np.ndarray,
) -> np.ndarray:
    """
    Build rotation matrix R for each frame.
    R columns = [forward, lateral_normalized, up_normalized] in global coords.

    Parameters
    ----------
    origin  : (N, 3) — not used here but kept for reference
    lateral : (N, 3) — e.g. right_hip - left_hip
    up      : (N, 3) — e.g. neck - pelvis

    Returns
    -------
    R : (N, 3, 3) — columns are local axes in global coordinates
    """
    lat = normalize(lateral)
    u   = normalize(up)
    fwd = normalize(np.cross(lat, u))
    # Re-orthogonalize up
    u   = normalize(np.cross(fwd, lat))

    R = np.stack([fwd, lat, u], axis=-1)  # (N, 3, 3), columns = axes
    return R


def pelvis_frame(
    parts_df: pd.DataFrame,
    team: int,
    jersey: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pelvis segment frame.

    Returns
    -------
    frames  : frame numbers (N,)
    origins : pelvis positions (N, 3)
    R       : rotation matrices (N, 3, 3)
    """
    lhip  = get_part(parts_df, team, jersey, 11)
    rhip  = get_part(parts_df, team, jersey, 13)
    pelv  = get_part(parts_df, team, jersey, 12)
    neck  = get_part(parts_df, team, jersey, 5)

    shared_frames = set(lhip["frame"]) & set(rhip["frame"]) & set(pelv["frame"]) & set(neck["frame"])
    mask_lhip = lhip["frame"].isin(shared_frames)
    mask_rhip = rhip["frame"].isin(shared_frames)
    mask_pelv = pelv["frame"].isin(shared_frames)
    mask_neck = neck["frame"].isin(shared_frames)

    lhip_xyz = xyz(lhip[mask_lhip])
    rhip_xyz = xyz(rhip[mask_rhip])
    pelv_xyz = xyz(pelv[mask_pelv])
    neck_xyz = xyz(neck[mask_neck])
    frame_nums = pelv[mask_pelv]["frame"].values

    lateral = rhip_xyz - lhip_xyz
    up      = neck_xyz - pelv_xyz

    R = build_segment_frame(pelv_xyz, lateral, up)
    return frame_nums, pelv_xyz, R


def to_local(R_global: np.ndarray, v_global: np.ndarray) -> np.ndarray:
    """
    Express global vectors v_global in the local segment frame.

    R_global : (N, 3, 3) — columns = local axes in global coords
    v_global : (N, 3)
    returns  : (N, 3) in local coordinates
    """
    # R.T transforms global -> local
    return np.einsum("nij,nj->ni", np.transpose(R_global, (0, 2, 1)), v_global)


# ============================================================
# Level 3 — Angular velocity
# ============================================================

def angular_velocity(R: np.ndarray, fs: float) -> np.ndarray:
    """
    Compute angular velocity ω(t) from a time series of rotation matrices.

    Uses: Omega = Rdot @ R.T  (skew-symmetric matrix)
    Then extracts ω from Omega.

    Parameters
    ----------
    R  : (N, 3, 3)
    fs : sampling frequency

    Returns
    -------
    omega : (N, 3) in rad/s
    """
    dt = 1.0 / fs
    Rdot = np.gradient(R, dt, axis=0)
    Omega = np.einsum("nij,nkj->nik", Rdot, R)  # Rdot @ R.T

    # Extract ω from skew-symmetric Omega: [w3, -w2; w1]
    omega = np.stack([
        Omega[:, 2, 1],   # wx
        Omega[:, 0, 2],   # wy
        Omega[:, 1, 0],   # wz
    ], axis=1)
    return omega


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """
    Project a noisy rotation matrix back onto SO(3) via SVD.
    Apply per-frame if drift causes det(R) to deviate from +1.
    """
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn


def validate_rotation_matrices(R: np.ndarray, tol: float = 1e-4) -> dict:
    """
    Sanity check for a batch of rotation matrices.
    Returns dict with fraction that pass orthogonality and det checks.
    """
    N = R.shape[0]
    I3 = np.eye(3)
    ortho_errs = np.array([np.max(np.abs(R[i].T @ R[i] - I3)) for i in range(N)])
    dets = np.array([np.linalg.det(R[i]) for i in range(N)])
    return {
        "n_frames": N,
        "ortho_ok_frac": float(np.mean(ortho_errs < tol)),
        "det_ok_frac": float(np.mean(np.abs(dets - 1.0) < tol)),
        "max_ortho_err": float(np.max(ortho_errs)),
    }
