# Ajax Hackathon — Claude Code Context

## What the data actually is
NOT wearable/GPS sensor data. This is **3D skeleton tracking data** from TRACAB (TF15 format),
captured by stadium cameras at 25–60 Hz. Each frame contains:
- 21 body keypoints (x, y, z) per player — units: **centimeters from pitch center**
- Ball position (cm) + ball velocity (m/s, already in SI)
- Frame number → time via: t = frame_number / framerate

**Always convert positions to meters immediately: multiply by 0.01**

## Coordinate system
- Origin (0,0,0) = pitch center
- X = pitch length axis (goal to goal)
- Y = pitch width axis (touchline to touchline)
- Z = vertical height (0 = ground)
- Right-handed system. Note: X direction depends on which half/which team is attacking.
  Normalize attacking direction per half if building directional features.

## Body part IDs (part_id -> name)
```
1:left_ear, 2:nose, 3:right_ear, 4:left_shoulder, 5:neck,
6:right_shoulder, 7:left_elbow, 8:right_elbow, 9:left_wrist, 10:right_wrist,
11:left_hip, 12:pelvis, 13:right_hip, 14:left_knee, 15:right_knee,
16:left_ankle, 17:right_ankle, 18:left_heel, 19:left_toe, 20:right_heel, 21:right_toe
```
Pelvis (12) is the standard single-point player position proxy.

## Data shape after flattening
- parts_df: one row per (frame, player, body_part)
  columns: frame, t, team, jersey, part_id, part, x, y, z  (positions in meters)
- ball_df: one row per frame
  columns: frame, t, bx, by, bz (meters), bvx, bvy, bvz (m/s)

## Analysis levels
- Level 0: treat each body point as a 3D time series
  -> speed, acceleration, sprint metrics, distances, ball contact detection
- Level 1: angles from vectors (dot product) — no rotation matrices needed
  -> knee bend, head-to-ball angle, body orientation yaw
- Level 2: segment frames (rotation matrices R)
  -> express metrics relative to body
- Level 3: angular velocity (omega = skew(Rdot @ R.T))
  -> rotational kinematics, joint angular velocity

For a 14-hour hackathon: Level 0 + Level 1 is the realistic and valuable target.

## Critical implementation notes
1. Derivatives amplify noise: always smooth positions with Savitzky-Golay before differentiating.
   Default: window_s=0.25s, poly=3. Use shorter window (0.1s) near contact events.
   Use scipy.signal.savgol_filter with deriv=0,1,2 for pos/vel/acc in one pass.
2. Speed sanity check: player pelvis speed should never exceed ~10-12 m/s.
   Ball speed 0-40 m/s. If you see 50-100 m/s: unit mismatch (forgot cm->m).
3. Rotation matrix validity: R.T @ R = I, det(R) = +1. Use SVD projection if drift occurs.
4. Ball contact detection: local minima in ball-to-foot distance + spike in ball acceleration.

## Project structure
```
hackathon/
├── CLAUDE.md               <- this file, auto-read by Claude Code
├── scripts/
│   ├── tf15_loader.py      <- Parquet -> parts_df + ball_df
│   └── kinematics.py       <- smoothing, derivatives, angles, segment frames, omega
├── notebooks/
│   └── 01_explore.ipynb    <- main exploration notebook
├── data/raw/               <- drop .parquet files here (gitignored)
└── data/processed/
```

## Preferred coding style
- pandas for data wrangling and joins
- numpy for all array math (vectorized, no Python loops over frames)
- plotly for interactive visualization in Jupyter
- scipy.signal for filtering
- Functions take (parts_df, team, jersey) so they work for any player
