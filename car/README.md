# R2 self-driving package (runs on the car)

Copy the files of THIS folder (not the subfolders) to `~/temp/training/` on the Pi (= `/root/temp/training/` inside docker).
Each network is 2 files, `.npz` + `_img.onnx`: keep them in the SAME folder and do NOT rename them (renamed -> the car will not run).

## Run
```bash
cd /root/temp/training
python3 policy_node.py --ros-args -p route:=$PWD/route.npz -p loop:=true -p enable_button:=10 -p v_limit:=0.2
```
- Button 10 (Select) on the gamepad = self-driving ON / OFF. Starts OFF.
- Loads `policy_DIFFUSION_lidar_depth_anh_v3.npz` by default (a newly trained network: add `-p policy:=$PWD/<name>.npz`).
- Race N laps: replace `-p loop:=true` with `-p race_laps:=1`.

Trained network: file `policy_DIFFUSION_lidar_depth_anh_v3` (Diffusion, 54 episodes, early stop at epoch 254; 97.3% correct turn direction on validation).

It uses: lidar + goal on the loop + depth camera + floor color + color image. Required topics:
`/scan`, `/camera/color/image_raw`, `/camera/depth/image_raw`, `/camera/depth/camera_info`, TF `map -> base_footprint`.
Required on the car: numpy, onnxruntime (falls back to OpenCV dnn if missing).

## Safety layers (in policy_node.py)
1. Anything within +/-20 deg straight ahead closer than 0.30 m -> stop (lidar, depth, floor color).
2. **Body corridor**: a 2 x 0.12 m wide band (car is 0.19 m wide) along the path the car is about to drive for the current steering;
   a lidar point in the band closer than 0.30 m -> stop. Catches objects at the CORNERS / SIDES of the car.
3. Blocked > 1.5 s -> BACK UP 1.5 s -> ESCAPE toward the open side (extended up to 3 s if not yet past the obstacle; blocked again
   within 6 s -> escape to the SAME side) -> hand control back to the network.
4. Lidar lost > 0.5 s, image older than 1 s, error in the control loop -> stop.

**Blind spot:** objects LOWER than the lidar scan plane (cans, small boxes) right next to the car's corners. The camera only sees floor farther than ~0.34 m.
(`-p low_mem:=true` = experimental memory of low objects; OFF because it stops wrongly on ~13% of steps.)

## Log
- Every 1 s: `v=... w=... | front=... | cam: ... | floor color: ...`; every 5 s: `[5 s] N steps: run x%, SAFETY v=0 y%, DODGE z% ...`.
- `SAFETY: obstacle ahead 0.28 m (source @ angle) | left60 .. right60 .. net steer ..` = why the car stopped.
- `body corridor` = the band along the car's path; `BACK UP`; `DODGE: small obj @ (x, y) m -> steer a -> b (LEFT/RIGHT)` = early dodge
  of a small object; `ESCAPE: LEFT/RIGHT, steer ..` = escape toward open space.
- **Black box**: press OFF -> prints the last 3 s + saves `hopden/tat_*.npz` (lidar, image, commands, pose). Car about to crash -> press OFF immediately.
- An occasional `SLOW compute ... max >100 ms` is normal on the Pi.

## Parameters worth tuning
| Parameter | Default | When to change |
|---|---|---|
| `v_limit` | 0.25 (use 0.2) | Maximum speed |
| `stop_dist` | 0.30 m | Stop distance (from the lidar center) |
| `stop_half` | 20 deg | Half-angle of the straight-ahead stop zone |
| `stop_halfw` | 0.12 m | Half-width of the body corridor; still scrapes sides -> 0.13; stops at gaps it could pass -> 0.11 |
| `dodge` | true | Early dodge: a SMALL lidar object (bottle, can, chair leg; cluster < 20 cm) on the network's path within 0.8 m -> smallest steering change that passes it with ~7.5 cm margin, never toward a wall. Log: `DODGE`. Off: `-p dodge:=false` |
| `dodge_halfw` | 0.17 m | Clearance half-width around small objects; passes too close -> 0.19 |
| `blackbox` | true | Save a black box when pressing OFF |
