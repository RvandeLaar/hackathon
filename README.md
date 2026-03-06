# Ajax x Team Rockstars IT — Hackathon

3D skeleton tracking data analysis (TF15 / TRACAB format).

## Setup

```bash
bash setup.sh
source .venv/bin/activate
cd notebooks && jupyter notebook
```

In VS Code: `Cmd/Ctrl+Shift+P` → "Python: Select Interpreter" → choose `.venv/bin/python`.
Then open a `.ipynb` file and select kernel **"Ajax Hackathon"**.

## Project structure

```
ajax-hackathon/
├── CLAUDE.md                     # Claude Code reads this automatically
├── scripts/
│   ├── tf15_loader.py            # TF15 parquet -> parts_df + ball_df
│   └── kinematics.py             # Smoothing, angles, segment frames, omega
├── notebooks/
│   └── 01_explore.ipynb          # Main exploration notebook
├── data/
│   ├── raw/                      # Drop your .parquet files here
│   └── processed/
└── outputs/
```

## Quick start

```python
from scripts.tf15_loader import load_tf15, list_players
from scripts.kinematics import get_pelvis, smooth_pos_vel_acc, speed_series

meta, parts_df, ball_df = load_tf15("data/raw/match.parquet")
players = list_players(parts_df)

# Speed for player (team=1, jersey=10)
pos = get_pelvis(parts_df, team=1, jersey=10)
_, vel, acc = smooth_pos_vel_acc(pos, fs=meta.framerate)
speed = speed_series(vel)  # m/s
```

## What the data is

- 21 body keypoints (x, y, z) per player per frame — camera-based tracking, **not** wearables
- Positions in **centimeters** from pitch center (loader converts to meters automatically)
- Ball position (cm) + velocity (m/s, already SI)
- Sampling: 25–60 Hz depending on match file

## Analysis levels from the primer

| Level | What you get | Key tools |
|---|---|---|
| 0 | Speed, acceleration, sprint metrics, ball contacts | `smooth_pos_vel_acc`, `detect_ball_contacts` |
| 1 | Angles: knee bend, head-to-ball, body orientation | `knee_angle`, `head_to_ball_angle` |
| 2 | Segment frames, local coordinates | `pelvis_frame`, `to_local` |
| 3 | Angular velocity, joint rotation rates | `angular_velocity` |

For a 14-hour hackathon, Level 0 + Level 1 is the realistic target.
