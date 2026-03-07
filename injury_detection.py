from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Set

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.signal import savgol_filter

# ── ACL detection helpers ─────────────────────────────────────────────────────
_AXIAL_ROTATION_THRESHOLD_DEG = 20.0
_VALGUS_THRESHOLD_DEG         = 20.0


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n < 1e-12 else v / n


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.arccos(np.clip(np.dot(_normalize(u), _normalize(v)), -1.0, 1.0)))


def is_acl_injury_risk(
    frame: dict,
    axial_threshold_deg: float = _AXIAL_ROTATION_THRESHOLD_DEG,
    valgus_threshold_deg: float = _VALGUS_THRESHOLD_DEG,
) -> bool:
    """
    Assess ACL injury risk for one leg in one frame.

    Args:
        frame: {
            "frame":  int,
            "side":   "left" | "right",
            "hip":    [x, y, z],   # meters
            "knee":   [x, y, z],   # meters
            "ankle":  [x, y, z],   # meters
        }
        axial_threshold_deg:  flag if axial rotation exceeds this (degrees).
        valgus_threshold_deg: flag if knee valgus deviation exceeds this (degrees).

    Returns:
        True if ACL risk detected (both axial rotation AND valgus exceed thresholds).
    """
    hip   = np.array(frame["hip"],   dtype=float)
    knee  = np.array(frame["knee"],  dtype=float)
    ankle = np.array(frame["ankle"], dtype=float)

    # Axial rotation: angle between femur and tibia projected onto XY plane
    vector_femur = knee  - hip
    vector_tibia = ankle - knee
    axial_rotation_deg = np.degrees(_angle_between(vector_femur[:2], vector_tibia[:2]))

    # Knee valgus: lateral deviation of knee from the hip-ankle line
    hip_to_ankle   = ankle - hip
    segment_length = np.linalg.norm(hip_to_ankle)
    if segment_length < 1e-6:
        return False
    t = np.dot(knee - hip, hip_to_ankle) / (segment_length ** 2)
    projected_knee = hip + t * hip_to_ankle
    valgus_deg = np.degrees(
        np.arctan2(np.linalg.norm(knee - projected_knee), segment_length)
    )

    return bool(
        axial_rotation_deg > axial_threshold_deg
        and valgus_deg > valgus_threshold_deg
    )


# ── Body-part ID constants ────────────────────────────────────────────────────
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

PELVIS_ID     = 12
LEFT_HIP_ID   = 11
RIGHT_HIP_ID  = 13
LEFT_KNEE_ID  = 14
RIGHT_KNEE_ID = 15
LEFT_ANKLE_ID  = 16
RIGHT_ANKLE_ID = 17


# ── Configuration ─────────────────────────────────────────────────────────────
@dataclass
class DetectorConfig:
    framerate: float = 25.0

    # Activity filter: only run full analysis on frames where the player
    # is moving above this pelvis speed (m/s). Expanded by a sliding window.
    activity_speed_ms: float = 2.0

    # How many frames to include before/after each active frame.
    # At 25 Hz, 25 frames = 1 second of context on each side.
    activity_window_frames: int = 25

    # Savitzky-Golay smoothing before differentiating.
    # window_s=0.25s @ 25 Hz → 7-sample window.
    savgol_window_s: float = 0.25
    savgol_poly: int = 3


# ── Abstract strategy ─────────────────────────────────────────────────────────
class RiskStrategy(ABC):
    """
    Base class for all injury-risk mechanisms.

    To add a new check (e.g. hamstring, ankle sprain):
      1. Subclass RiskStrategy.
      2. Declare target_part_ids — the part(s) the risk flag is written to.
      3. Implement compute() — return only rows where risk == 1.
      4. Register with: detector.register_strategy(YourStrategy())
    """

    @property
    @abstractmethod
    def target_part_ids(self) -> Set[int]:
        """Part IDs this strategy writes risk flags to."""
        ...

    @property
    @abstractmethod
    def injury_codes(self) -> List[str]:
        """All injury code strings this strategy can produce (e.g. ['LACL', 'RACL'])."""
        ...

    @abstractmethod
    def compute(
        self,
        player_df: pd.DataFrame,
        active_frames: Set[int],
        config: DetectorConfig,
    ) -> pd.DataFrame:
        """
        Compute risk flags for one player.

        Args:
            player_df:     All rows for this player (all parts, all frames).
                           Positions are in meters. Sorted by frame.
            active_frames: Set of frame numbers to analyze. Frames outside
                           this set are skipped (risk stays 0) for performance.
            config:        Shared detector configuration.

        Returns:
            DataFrame with columns [frame, part_id, injury_code].
            Return only flagged rows. Empty DataFrame = no risk.
        """
        ...


# ── ACL risk strategy ─────────────────────────────────────────────────────────
class ACLRiskStrategy(RiskStrategy):
    """
    ACL injury risk proxy based on the knee flexion angle.

    Angle is measured at the knee joint, formed by the vectors:
        v1 = pelvis  → knee   (thigh proxy)
        v2 = ankle   → knee   (shank proxy, pointing upward)

    angle = arccos( dot(v1_unit, v2_unit) )  [degrees]

    ACL tears are associated with:
      - Near-full extension (small flexion, large angle) during landing/cutting.
      - Knee valgus collapse (lateral deviation) — not yet implemented here.

    Applied to both left knee (parts 12, 14, 16) and right knee (12, 15, 17).

    TODO: validate thresholds with a sports medicine expert.
    TODO: add valgus detection using the coronal-plane lateral deviation of
          the knee relative to the hip-ankle line.
    """

    # Angle threshold for hyperextension detection (degrees).
    # TODO: tune with sports medicine expert.
    HYPEREXTENSION_THRESHOLD_DEG: float = 170.0

    # One entry per side. Drives both data extraction and output labelling.
    _SIDES = [
        {
            "side":         "left",
            "hip_id":       LEFT_HIP_ID,
            "knee_id":      LEFT_KNEE_ID,
            "ankle_id":     LEFT_ANKLE_ID,
            "injury_code":  "LACL",
        },
        {
            "side":         "right",
            "hip_id":       RIGHT_HIP_ID,
            "knee_id":      RIGHT_KNEE_ID,
            "ankle_id":     RIGHT_ANKLE_ID,
            "injury_code":  "RACL",
        },
    ]

    _RELEVANT_PART_IDS = {
        LEFT_HIP_ID, RIGHT_HIP_ID,
        LEFT_KNEE_ID, RIGHT_KNEE_ID,
        LEFT_ANKLE_ID, RIGHT_ANKLE_ID,
    }

    @property
    def injury_codes(self) -> List[str]:
        return [s["injury_code"] for s in self._SIDES]

    @property
    def target_part_ids(self) -> Set[int]:
        return {LEFT_KNEE_ID, RIGHT_KNEE_ID}

    def compute(
        self,
        player_df: pd.DataFrame,
        active_frames: Set[int],
        config: DetectorConfig,  # noqa: ARG002 — reserved for future use (e.g. per-player thresholds)
    ) -> pd.DataFrame:
        """Build per-side profiles for each active frame, delegate risk to _analyze_side."""
        side_profiles = self._build_side_profiles(player_df, active_frames)

        records = []
        for profile in side_profiles:
            if self._analyze_side(profile):
                records.append({
                    "frame":        profile["frame"],
                    "part_id":      LEFT_KNEE_ID if profile["side"] == "left" else RIGHT_KNEE_ID,
                    "injury_code":  profile["injury_code"],
                })

        if not records:
            return pd.DataFrame(columns=["frame", "part_id", "injury_code"])
        return pd.DataFrame(records)

    def _build_side_profiles(
        self,
        player_df: pd.DataFrame,
        active_frames: Set[int],
    ) -> List[Dict]:
        """
        Returns a flat list of per-side dicts, one entry per (frame, side).
        Each side is checked independently — a tracking gap on the right does
        not discard the left side of the same frame.

        Output shape per entry:
        {
            "frame":        234280,
            "side":         "left",           # or "right"
            "injury_code":  "LACL",           # or "RACL"
            "hip":          [x, y, z],
            "knee":         [x, y, z],
            "ankle":        [x, y, z],
        }
        """
        sub = player_df[
            player_df["part_id"].isin(self._RELEVANT_PART_IDS)
            & player_df["frame"].isin(active_frames)
        ]

        # Index raw positions by frame → part_id for fast lookup
        frame_parts: Dict[int, Dict[int, List]] = {}
        for row in sub.itertuples(index=False):
            frame_parts.setdefault(row.frame, {})[row.part_id] = [row.x, row.y, row.z]

        profiles = []
        for frame_num, parts in frame_parts.items():
            for side in self._SIDES:
                h, k, a = side["hip_id"], side["knee_id"], side["ankle_id"]
                if h in parts and k in parts and a in parts:
                    profiles.append({
                        "frame":       frame_num,
                        "side":        side["side"],
                        "injury_code": side["injury_code"],
                        "hip":         parts[h],
                        "knee":        parts[k],
                        "ankle":       parts[a],
                    })

        return profiles

    def _analyze_side(self, profile: Dict) -> bool:
        """
        Assess ACL risk for one leg in one frame.

        Args:
            profile: {
                "frame":        int,
                "side":         "left" | "right",
                "injury_code":  "LACL" | "RACL",
                "hip":          [x, y, z],   # meters
                "knee":         [x, y, z],   # meters
                "ankle":        [x, y, z],   # meters
            }

        Returns:
            True if ACL risk detected, False otherwise.

        TODO: replace stub with real angle computation.
        Planned:
            hip, knee, ankle = np.array(profile["hip"]), ...
            v1 = hip   - knee   (thigh vector, pointing up)
            v2 = ankle - knee   (shank vector, pointing down)
            angle = degrees(arccos(clip(dot(v1,v2) / (norm(v1)*norm(v2)), -1, 1)))
            return angle > HYPEREXTENSION_THRESHOLD_DEG
        """
        return is_acl_injury_risk(profile)


# ── Main detector class ───────────────────────────────────────────────────────
class InjuryDetector:
    """
    Annotates parts_df with a 'risk' column (int: 0 = no risk, 1 = at risk).

    Usage:
        config   = DetectorConfig(framerate=25.0)
        detector = InjuryDetector(config)
        annotated_df = detector.analyze(parts_df)

    Extend without changing this class:
        detector.register_strategy(HamstringRiskStrategy())
    """

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.config = config or DetectorConfig()
        self._strategies: List[RiskStrategy] = [ACLRiskStrategy()]

    def register_strategy(self, strategy: RiskStrategy) -> None:
        """Register an additional injury-risk strategy."""
        self._strategies.append(strategy)

    def analyze(self, parts_df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a copy of parts_df with one column per injury code (e.g. LACL, RACL)
        and an injury_type column listing all active codes per row.

        Columns added:
          risk         int (0 / 1)  — 1 if any injury code is active for this row
          injury_type  list[str]    — active codes, e.g. ['LACL'], ['LACL','RACL'], or []

        Processes one player at a time. For each player:
          1. Determine active frames via pelvis-speed gating + window expansion.
          2. Run each registered strategy on those frames only.
          3. Merge all flagged rows back in one vectorized pass.
        """
        result = parts_df.copy()

        # Collect all injury codes across strategies and initialise their columns
        all_codes: List[str] = []
        for strategy in self._strategies:
            all_codes.extend(strategy.injury_codes)
        for code in all_codes:
            result[code] = 0

        flag_records: List[pd.DataFrame] = []

        for (team, jersey), player_df in parts_df.groupby(["team", "jersey"]):
            active_frames = self._get_active_frames(player_df)

            for strategy in self._strategies:
                flags = strategy.compute(player_df, active_frames, self.config)
                if flags.empty:
                    continue
                flags = flags.copy()
                flags["team"]   = team
                flags["jersey"] = jersey
                flag_records.append(flags[["team", "jersey", "frame", "part_id", "injury_code"]])

        if flag_records:
            flag_df = pd.concat(flag_records, ignore_index=True)

            # One merge per injury code — use _flag as temp name to avoid column collision
            for code in all_codes:
                code_rows = (
                    flag_df[flag_df["injury_code"] == code]
                    [["team", "jersey", "frame", "part_id"]]
                    .drop_duplicates()
                    .assign(_flag=1)
                )
                result = result.merge(
                    code_rows,
                    on=["team", "jersey", "frame", "part_id"],
                    how="left",
                )
                result[code] = result.pop("_flag").fillna(0).astype(int)

        # injury_type: list of active codes per row ([] when none)
        result["injury_type"] = result[all_codes].apply(
            lambda row: [c for c in all_codes if row[c] == 1],
            axis=1,
        )

        # risk: 1 if any injury code is active, 0 otherwise
        result["risk"] = result[all_codes].any(axis=1).astype(int)

        # Drop individual code columns — risk + injury_type carry the full picture
        result = result.drop(columns=all_codes)

        return result

    def _get_active_frames(self, player_df: pd.DataFrame) -> Set[int]:
        """
        Returns the set of frame numbers that need full analysis for this player.

        Two-pass strategy:
          1. Smooth pelvis XY positions with Savitzky-Golay, differentiate to get speed.
          2. Primary active = frames where speed >= activity_speed_ms.
          3. Dilate the primary mask by ±activity_window_frames using binary_dilation
             so that deceleration phases after sprints are also captured.

        Falls back to all frames when there is too little data for smoothing.
        """
        cfg = self.config
        pelvis = player_df[player_df["part_id"] == PELVIS_ID].sort_values("frame")
        all_frames = set(player_df["frame"].unique())

        if pelvis.empty:
            return all_frames

        frames = pelvis["frame"].values
        n = len(frames)

        # Minimum samples for Savitzky-Golay: odd, >= poly + 2
        window_samples = max(
            int(cfg.savgol_window_s * cfg.framerate),
            cfg.savgol_poly + 2,
        )
        if window_samples % 2 == 0:
            window_samples += 1

        if n < window_samples:
            return all_frames  # too few frames → analyze everything

        dt = 1.0 / cfg.framerate
        vx = savgol_filter(pelvis["x"].values, window_samples, cfg.savgol_poly, deriv=1, delta=dt)
        vy = savgol_filter(pelvis["y"].values, window_samples, cfg.savgol_poly, deriv=1, delta=dt)
        speed = np.sqrt(vx**2 + vy**2)

        primary_mask = speed >= cfg.activity_speed_ms

        # If no frame passes the speed gate, fall back to all frames.
        # Avoids silently skipping players who are slow in the loaded window
        # (e.g. goalkeepers, or a short clip where everyone is walking).
        if not primary_mask.any():
            return all_frames

        # Expand active regions: injury risk persists into deceleration
        w = cfg.activity_window_frames
        struct = np.ones(2 * w + 1, dtype=bool)
        active_mask = binary_dilation(primary_mask, structure=struct)

        return set(frames[active_mask].tolist())
