# Training the R2 car to drive itself and avoid obstacles (beginner's guide)

This guide takes you from start to finish: **drive the car by hand to record data → copy it to the laptop → train a network → copy the network to the car → let the car drive itself**.
You do not need to know anything about AI. Type the commands exactly and follow the steps in order.

> All programs print their messages in English. This guide quotes those messages and explains what they mean.

---

## 0. The idea in 1 minute

- The car **learns by imitating the human driver**. You drive it with the gamepad around the track and steer around obstacles. Meanwhile the car records what it "sees" (lidar, camera, position) and what you command (speed, steering).
- The laptop uses that data to **train** a neural network. The network learns the rule "when the scene looks like this, the driver does that".
- The trained network is copied to the car, and the car drives itself with it. There is always a separate **safety layer** too: if something gets too close, the car stops by itself, backs up and escapes.

**Golden rule: the network is only as good as the data you record.** Drive sloppily and the car drives sloppily. Never dodge left and the car never learns to dodge left.

Time for one full round: about 1 hour of recording, 15–60 minutes of training, about 15 minutes of testing on the car.

---

## 1. Machines and folders

| Where | What | Path |
|---|---|---|
| **Laptop** | Machine with a GPU, used for training | the `laptop/` folder of this repo (run the laptop commands from there; datasets go there too) |
| **Pi on the car** | The car's computer, IP `192.168.1.11`, user `pi` | `~/temp/` |
| **Docker on the Pi** | ROS2 runs in a docker container; its name changes after every restart (find it with `docker ps`) | the Pi's `~/temp` = `/root/temp` inside docker |

On the car:
- `~/temp/data_recorder.py`: the data recorder.
- `~/temp/training/`: networks, `policy_node.py` (the self-driving program), `policy_common.py`, `route.npz`.
- `~/temp/dataset_camN/`: recorded data.

On the laptop:
- `train.py`: the training program.
- `train_car.sh`: one-command training. Use this one.
- `check_dataset.py`: checks the data before training.
- `offline_check.py`: tests a network on real recorded data, without the car.
- `package_results.py`: packages a network for the car.
- `plot_progress.py`: plots training progress.
- `make_route.py`: creates the loop `route.npz`.

---

## 2. Laptop setup (once)

The laptop needs an NVIDIA GPU with a driver. Check with `nvidia-smi`: it must print the card's name.

```bash
conda create -n car python=3.10 -y
conda activate car
pip install torch torchvision numpy matplotlib onnx onnxruntime opencv-python
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```

By default `train_car.sh` uses the Python of the `env_isaaclab` environment on the current laptop. If you use a different environment, put `PY=$(which python)` in front of the command. For example:
```bash
PY=$(which python) bash train_car.sh dataset_all v4 diffusion
```

SSH into the car without a password (no key yet? run `ssh-copy-id pi@192.168.1.11`):
```bash
ssh pi@192.168.1.11
docker ps --format '{{.Names}}'            # name of the ROS2 container, e.g. eloquent_banach
docker exec -it <container> bash          # enter docker (where ROS2 runs)
```

---

## 3. Start the car

1. Power on the car. Wait for the Pi to boot (about 1 minute).
2. Open **terminals inside docker** (each one: `ssh pi@192.168.1.11`, then `docker exec -it <container> bash`).
3. Start everything as you would for manual driving. All 5 of these must be running:
   - chassis (motors + odometry)
   - lidar (topic `/scan`)
   - Astra camera (topics `/camera/color/image_raw`, `/camera/depth/image_raw`)
   - **localization in the map** (AMCL; in RViz the car must sit at the right place on the map)
   - gamepad (topic `/joy`)

   The commands used with this car (one terminal each, inside docker; `car/config/` of this repo = `/root/temp/` on the car):
   ```bash
   ros2 launch yahboomcar_nav laser_bringup_launch.py                 # chassis, IMU, gamepad (/joy), lidar
   bash /root/temp/ekf/start_ekf_imu.sh                               # EKF with IMU -> /odom (replaces Yahboom's EKF)
   ros2 launch nav2_bringup localization_launch.py map:=/root/temp/maps/my_map.yaml   # AMCL on the map
   ros2 launch astra_camera astro_pro_plus.launch.xml depth_registration:=true         # depth + color camera
   ```
   If the camera says `Resource busy` or only one Astra device shows in `lsusb`, power-cycle the car.
4. Quick check inside docker:
   ```bash
   ros2 topic hz /scan                          # ~10 Hz
   ros2 topic hz /camera/depth/image_raw        # shows a rate
   ros2 run tf2_ros tf2_echo map base_footprint # prints a pose, no errors
   ```

**Set the car's starting pose correctly in RViz (2D Pose Estimate).** Wrong localization means wrong "position on the loop" data, and the network learns the wrong thing.

---

## 4. Recording data (the MOST important part)

### 4.1 Start the recorder
Inside docker (use a new folder name for each recording session: `dataset_cam3`, `dataset_cam4`, ...):
```bash
python3 /root/temp/data_recorder.py --ros-args -p use_camera:=true \
    -p out_dir:=/root/temp/dataset_cam3 -p base_frame:=base_footprint
```
Wait until you see the line `Ready. ... Saving to /root/temp/dataset_cam3`.

### 4.2 Gamepad buttons
| Button | Action |
|---|---|
| **Select** (button 10) | Press once to **START recording**, press again to **STOP + SAVE** it as 1 episode |
| **L2** (button 8) | While recording: **CANCEL** the current recording. Not recording: **DELETE** the episode just saved (moved to `trash/`) |
| Ctrl+C in the terminal | Save the episode being recorded (if any) and quit |

Each Select start → Select stop = **1 episode** (1 file `ep_....npz`). Episodes shorter than 30 steps (3 seconds) are dropped.

### 4.3 How to drive
- **Drive SLOWLY, about 0.2 m/s.** The car drives itself at 0.2 m/s. If you drive fast (0.5 m/s), the network learns reactions for a different speed.
- **Steer smoothly.** Avoid jerking left and right.
- **Each episode is about 1 lap (20–60 seconds).** If you mess up (crash, get lost), press **L2** immediately so bad data does not get in.
- **Move the obstacles every 1–2 episodes.** Put them in the middle of the track, off to the left, off to the right, near corners, 2 in a row.
- **Dodge on BOTH sides.** Obstacle on the RIGHT of the track → dodge LEFT. Obstacle on the LEFT → dodge RIGHT. The existing data has very few left dodges (only 1.7%), so **record more left dodges first**.
- **Hold the dodge until the car's REAR has fully passed the obstacle, then straighten.** Straighten too early and the car learns to clip corners.
- **Dodge early, about 0.5–0.7 m from the obstacle.** Do not rush up close and then swerve.
- **Use obstacles TALLER than the lidar scan plane** (boxes, bins taller than ~20 cm). Very low objects are invisible to the lidar; that is a blind spot.
  Black glossy objects (a black can) are also nearly invisible to lidar and depth: wrap them in white tape or paper.
- Also record a few episodes **with no obstacles**, so the car learns to drive a clean lap.

**How much is enough?** At least 20 episodes, 40 or more is better. Currently there are 54 episodes (`dataset_cam` 40 + `dataset_cam2` 14).

### 4.4 Copy the data to the laptop
On the laptop, inside the `laptop/` folder:
```bash
scp -r pi@192.168.1.11:~/temp/dataset_cam3 ./dataset_cam3
```

### 4.5 Check the data
```bash
python3 check_dataset.py dataset_cam3
python3 check_dataset.py dataset_cam dataset_cam2 dataset_cam3     # see the total
```
It prints every episode: steps, mean speed, left/right steering steps, % pose lost, camera present. At the end come the **WARNINGS**:
- `miss camera data / lose pose > 20%`: delete that episode (or re-record). You may have forgotten `use_camera:=true`, or localization was lost.
- `LEFT steering only x%`: record more left dodges.
- `Mean speed 0.4 m/s`: drive slower next time.
- `(none)`: the data is good.

To delete a bad episode, delete both `ep_xxx.npz` and `ep_xxx.csv` with the same name.

### 4.6 Merge recording sessions
Training uses **one folder**. Merge with symbolic links (no extra disk space):
```bash
cd dataset_all
ln -s ../dataset_cam3/ep_*.npz .
cd ..
ls dataset_all/*.npz | wc -l          # count the episodes
```

---

## 5. The loop `route.npz` (only when the track / map changes)

`route.npz` is the track loop on the map. The network uses it to know "where to head next".
If the track and the map **have not changed**, reuse the existing `route.npz` and **skip this step**.

When the track changes:
1. Record 1 episode **without obstacles**, driving down the middle for **1.2–1.5 laps**.
2. Create the route:
   ```bash
   python3 make_route.py dataset_cam3/ep_XXXX.npz route.npz
   # to drive the loop the other way:  add --reverse
   ```
3. It cuts out exactly 1 closed lap. A new route means you **must retrain** and copy the new `route.npz` to the car.

---

## 6. Training

### 6.1 Start training
```bash
bash train_car.sh dataset_all v4 diffusion
```
- `dataset_all`: the data folder.
- `v4`: a name you choose for this training run. Use a new name each time (`v4`, `v5`, ...) so nothing gets overwritten.
- `diffusion`: the network type. **Use diffusion** (it drives best so far). `mlp` is faster but dodges worse.

The script checks the GPU, then trains for about 15–60 minutes. Output:
`runs_cam/v4_diff.npz`, `runs_cam/v4_diff_img.onnx`, `runs_cam/v4_diff.log`.

If you see `No GPU found`: reboot the laptop (usually after a driver update).

### 6.2 Watch progress (in another terminal)
```bash
tail -f runs_cam/v4_diff.log
python3 plot_progress.py --glob 'runs_cam/v4_*.log' --live      # plot -> runs_cam/progress.png
```
It is normal for the **val loss** to go down and then level off. Training stops by itself when val stops improving (`Early stop at epoch N`).

### 6.3 Read the results
At the end of the log is the section `VALIDATION RESULTS` (data the network was **not trained on**). Example from the current network:
```
w (rad/s) : MAE 0.009 | R2 0.604
Correct turn direction (left/right) when the human turns: 97.3%
--- Only steps with an OBSTACLE/WALL NEAR (< 0.45 m, ... steps): R2 w 0.480, correct turn direction 98.8%
```
| Metric | Meaning | Good when |
|---|---|---|
| `Correct turn direction` | % of times the network turns the same way as the human | **> 95%** |
| `R2 w` | How closely the network's steering matches the human's (1 = identical) | > 0.5 |
| `R2 v` | Speed prediction. Usually near 0, **that is fine** (the car limits its own speed) | ignore |
| `OBSTACLE/WALL NEAR` line | Same metrics, only for steps close to an obstacle/wall | as above |

If a new version is clearly worse than the current network (e.g. correct turn direction < 90%), the new data usually has a problem. Go back to step 4.5.

### 6.4 "Dry-run" on the data (no car needed)
This runs the network **exactly as on the car** over the recorded episodes:
```bash
python3 offline_check.py runs_cam/v4_diff.npz --route route.npz --data dataset_cam3
```
Look at `correct turn direction` in the `TOTAL` section and at `turn dir OK` in the `near obstacle` line. For an honest score, use a folder of **new episodes that were not used for training**.

---

## 7. Package and copy to the car

### 7.1 Package
```bash
python3 package_results.py runs_cam/v4_diff.npz ../car/policy_DIFFUSION_v4
```
This makes 2 files: `../car/policy_DIFFUSION_v4.npz` and `../car/policy_DIFFUSION_v4_img.onnx`.
**Always copy both files. Do NOT rename them by hand** (the onnx file name is stored inside the npz; renaming breaks the car).

### 7.2 Copy to the car
```bash
scp ../car/policy_DIFFUSION_v4.npz ../car/policy_DIFFUSION_v4_img.onnx pi@192.168.1.11:~/temp/training/
# if the route changed:
scp route.npz pi@192.168.1.11:~/temp/training/
```

---

## 8. Let the car drive itself

Start the car as in **step 3** (chassis, lidar, camera, localization, gamepad). Then inside docker:
```bash
cd /root/temp/training
python3 policy_node.py --ros-args -p route:=$PWD/route.npz -p loop:=true -p enable_button:=10 -p v_limit:=0.2 \
    -p policy:=$PWD/policy_DIFFUSION_v4.npz
```
(Leave out the `-p policy:=...` line and the car uses the default network `policy_DIFFUSION_lidar_depth_anh_v3`.)

- **Select = self-driving ON / OFF.** It starts OFF.
- **Always hold the gamepad.** If the car is about to crash, **press Select immediately** to stop.
- First test of a new network: drive 1–2 laps **without obstacles**, then add obstacles.

### 8.1 Reading the on-screen log
| Log line | Meaning |
|---|---|
| `v=0.20 w=... \| front=1.2 m` | Normal, driving. `front` = free space ahead |
| `[5 s] ... run 100%` | Drove fine for the last 5 seconds |
| `SAFETY: obstacle ahead 0.28 m (lidar @ +20 deg) ...` | The safety layer stopped the car because of a close obstacle, with the source and angle |
| `... body corridor ...` | Stopped because something is in the body corridor the car is about to drive through (object at a corner / side) |
| `Blocked too long -> BACK UP then ESCAPE to the LEFT/RIGHT` | Blocked for more than 1.5 s: the car backs up and escapes to the LEFT/RIGHT, toward open space. This is normal |
| `DODGE: small obj @ (0.56, -0.10) m -> steer ... (LEFT)` | A small object (bottle, can) is on the path: the car steers a little to pass it. Normal |
| `SLOW compute ... max 150 ms` | The Pi computed a bit slowly. Occasional is normal |

### 8.2 Black box
Every time you press OFF, the car prints the last 3 seconds and saves `hopden/tat_YYYYmmdd_HHMMSS.npz` (`hopden` = black box).
If the car crashes or behaves strangely: **press OFF immediately**, then send the black box file and the log to the person in charge:
```bash
scp pi@192.168.1.11:~/temp/training/hopden/tat_*.npz ./hopden/
docker exec <container> bash -c 'ls -t /root/.ros/log/python3_*.log | head -1'   # run on the Pi: newest log file
```

---

## 9. Troubleshooting

| Symptom | Common cause | Fix |
|---|---|---|
| Car will not start, error: `_img.onnx` file not found | onnx file missing or renamed by hand | Copy **both files** from `package_results.py` again |
| Car stands still, log `Lidar data lost -> STOP` / `Net needs CAMERA but depth image stale / missing -> STOP` | Lidar or camera not started / frozen | Check `ros2 topic hz /scan` and the camera |
| Log `Not localized (AMCL) -> STOP` | Localization not started or pose not set | Start AMCL, set 2D Pose Estimate |
| Car drifts off the track, turns randomly | Wrong localization | Reset the pose in RViz (2D Pose Estimate) |
| Car always dodges to one side, crashes on the other | Data lacks dodges to that side | Record more dodges to that side, retrain |
| Car scrapes corners / sides when passing an obstacle | Data straightens too early | Re-record holding the dodge until the rear passes; or raise `stop_halfw` to 0.13 |
| Car stops at gaps wide enough to pass | Safety zone a bit too wide | Lower `stop_halfw` to 0.11 |
| Car hits low objects (cans, small boxes) | Lidar cannot see below its scan plane | Use taller obstacles. This is a hardware limit |
| `train_car.sh` says `No GPU found` | Driver / needs a reboot | Reboot, check `nvidia-smi` |
| Training log shows `skip ep_...: no camera image` | Episode recorded without `use_camera:=true` (skipped, not an error) | Remember `use_camera:=true` next time |

---

## 10. Run-time parameters (`-p name:=value`)

| Parameter | Default | Meaning |
|---|---|---|
| `policy` | current trained network | Network file (`$PWD/name.npz`) |
| `v_limit` | 0.25 | Maximum speed (m/s). **Use 0.2**, the same as when recording |
| `loop` | false | `true` = keep driving laps forever |
| `race_laps` | | Drive N laps then stop (instead of `loop`) |
| `stop_dist` | 0.30 | Stop if something is closer than this (m) |
| `stop_half` | 20 | Half-angle of the stop zone ahead (degrees) |
| `stop_halfw` | 0.12 | Half-width of the body corridor (m). The car is 0.19 m wide |
| `blackbox` | true | Save a black box when pressing OFF |

**Do not change** the camera settings in `train_car.sh` (`--cam-h 0.115 --cam-pitch -7.5 --fc-pitch -5.1`) unless the **camera is remounted**. If it is, measure the height and tilt again, then retrain.

---

## 11. One full round, summarized

```
[car]    start chassis + lidar + camera + localization + gamepad
[car]    python3 /root/temp/data_recorder.py --ros-args -p use_camera:=true -p out_dir:=/root/temp/dataset_camN -p base_frame:=base_footprint
         -> drive slowly at 0.2 m/s, dodge on BOTH sides, Select = record/save, L2 = cancel
[laptop] scp -r pi@192.168.1.11:~/temp/dataset_camN ./dataset_camN
[laptop] python3 check_dataset.py dataset_camN
[laptop] cd dataset_all && ln -s ../dataset_camN/ep_*.npz . && cd ..
[laptop] bash train_car.sh dataset_all vN diffusion
[laptop] python3 package_results.py runs_cam/vN_diff.npz ../car/policy_DIFFUSION_vN
[laptop] scp ../car/policy_DIFFUSION_vN* pi@192.168.1.11:~/temp/training/
[car]    python3 policy_node.py --ros-args -p route:=$PWD/route.npz -p loop:=true -p enable_button:=10 -p v_limit:=0.2 -p policy:=$PWD/policy_DIFFUSION_vN.npz
```
