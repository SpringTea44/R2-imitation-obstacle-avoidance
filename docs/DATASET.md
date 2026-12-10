# Yahboom R2 manual-driving dataset (used to train the network)

- `dataset_cam/`  : 40 episodes, recorded 22/08/2025
- `dataset_cam2/` : 14 episodes, recorded 23/08/2025 (extra dodges)
- `route.npz`     : the track loop (goal for the network), made with make_route.py
- Cancelled episodes (the trash/ folders) are excluded.
- The network was trained on both folders (54 episodes). Merge: `mkdir dataset_all && ln -s ../dataset_cam*/ep_*.npz dataset_all/`

## Statistics (check_dataset.py)
```
=== TOTAL: 54 episodes, 8264 moving steps (13.8 min)
    steer LEFT 144 steps (1.7%), steer RIGHT 4211 steps (51.0%), mean speed 0.49 m/s

WARNINGS:
  - LEFT steering only 1.7% -> the network will NOT learn to dodge left. Record more LEFT dodges (put obstacles on the RIGHT side of the track).
  - Mean speed 0.49 m/s, but the car drives itself at 0.2 m/s -> drive slower, ~0.2 m/s.
```

## Figures (made with `python3 plot_dataset.py dataset_cam dataset_cam2 --out figures`)

**Where the car was driven.** All 54 paths follow the route loop; the spread shows the dodges around obstacles.
![trajectories](figures/trajectories.png)

**Steering and speed.** Almost every turn is to the RIGHT (51%); LEFT is only 1.7%, so the network rarely dodges left.
The human drove at ~0.48 m/s, while the car drives itself at 0.2 m/s.
![steering and speed](figures/steering_speed.png)

**Each episode.** Left steering (blue) appears mostly in dataset_cam2, the session recorded to add dodges.
![episodes](figures/episodes.png)

**What one step contains.** Color image, depth image and lidar, recorded together 10 times per second.
![sample frame](figures/sample_frame.png)

## Contents of one ep_YYYYmmdd_HHMMSS.npz file (10 Hz, N steps)
| Field | Shape | Meaning |
|---|---|---|
| t | (N,) | time (s, unix) |
| scan | (N, 360) float32 | lidar, 1 deg per ray (m); the lidar is mounted ROTATED 180 deg (front_deg 180) |
| angles_deg | (360,) | angle of each ray |
| pose | (N, 3) | x, y, yaw in the map (TF map->base_footprint, AMCL); NaN = localization lost |
| cmd | (N, 2) | gamepad command: v (m/s), steering (sent on linear.y, positive = LEFT) |
| steer_field | str | 'linear.y' |
| odom | (N, 2) | measured velocity from odometry (v, w) |
| depth | (N, 60, 80) uint16 | depth image (mm) |
| cam_K | (4,) | fx, fy, cx, cy for the 80x60 image |
| color | (N, 96, 128, 3) uint8 | RGB color image |

The .csv file with the same name is a per-step summary (x, y, yaw, command, odom, free space front/left/right) for Excel.

Camera settings for training: height 0.115 m, tilt -7.5 deg (depth), fc_pitch -5.1 deg (floor color).
