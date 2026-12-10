# R2 imitation driving with obstacle avoidance

A Yahboom ROSMASTER R2 (Ackermann) car learns to drive a loop and avoid obstacles by **imitating a human driver**.
A Diffusion policy reads lidar, the goal on the route loop, the depth camera, floor color and the color image, and
outputs speed and steering. Rule-based safety layers run on top of the network: stop, back up, escape, and dodge small objects early.

```
 drive by hand ──► record data ──► check data ──► train ──► check offline ──► package ──► copy to car ──► car drives itself
   (gamepad)        (car)           (laptop)       (laptop)   (laptop)          (laptop)                     (car)
```

- **Car:** Raspberry Pi, ROS 2 Foxy in docker, RPLidar, Astra Pro Plus depth camera, gamepad.
- **Laptop:** Linux, NVIDIA GPU, PyTorch.
- Trained network (validation): **97.3%** correct turn direction (98.8% near obstacles). See [docs/RUNS.md](docs/RUNS.md).

---

## Contents

- [Repository layout](#repository-layout)
- [Part A: run the trained network on the car (about 15 minutes)](#part-a-run-the-trained-network-on-the-car)
- [Part B: train your own network, from start to finish](#part-b-train-your-own-network-from-start-to-finish)
- [Part C: troubleshooting](#part-c-troubleshooting)
- [More documentation](#more-documentation)

---

## Repository layout

| Folder | Runs on | What |
|---|---|---|
| [car/](car/) | Pi, `~/temp/training/` | `policy_node.py` (self-driving node + safety layers), `policy_common.py`, trained network (`policy_DIFFUSION_lidar_depth_anh_v3.npz` + `_img.onnx`), `route.npz`, `cam_detect.py` (depth obstacle viewer), `bench.py` (network timing) |
| [car/recording/](car/recording/) | Pi, `~/temp/` | `data_recorder.py` (record manual driving), `joy_r2_smooth.py` / `joy_teleop.py` (gamepad driving), `map_live.py` (live map in the browser) |
| [car/tools/](car/tools/) | Pi, `~/temp/` (`turn_test.py`: `~/temp/ekf/`) | hardware checks: steering center, wheel / distance / turn tests |
| [car/config/](car/config/) | Pi, `~/temp/` | EKF with IMU (`ekf/`), Fast-DDS without shared memory, the map (`maps/`) |
| [laptop/](laptop/) | Laptop | `train.py`, `train_car.sh` (one-command training), `check_dataset.py`, `offline_check.py`, `make_route.py`, `package_results.py`, plotting scripts |
| [docs/](docs/) | | [dataset description](docs/DATASET.md), [training result](docs/RUNS.md), figures |

The dataset (363 MB) and the training checkpoint are too big for git. They are in the
[**Releases**](https://github.com/SpringTea44/R2-imitation-obstacle-avoidance/releases/tag/v1.0) page (v1.0):

| File | Size | What | SHA256 |
|---|---|---|---|
| [R2_dataset.tar.gz](https://github.com/SpringTea44/R2-imitation-obstacle-avoidance/releases/download/v1.0/R2_dataset.tar.gz) | 363 MB | 54 manual-driving episodes + route ([docs/DATASET.md](docs/DATASET.md)) | `0cf7003d…46d9bd12` |
| [R2_training_result.tar.gz](https://github.com/SpringTea44/R2-imitation-obstacle-avoidance/releases/download/v1.0/R2_training_result.tar.gz) | 8.7 MB | `network.pt` checkpoint, `network.npz` + `_img.onnx`, `train.log`, figures ([docs/RUNS.md](docs/RUNS.md)) | `3168c1f8…be52ced6` |

Check a download with `sha256sum R2_dataset.tar.gz` (full values in [docs/SHA256SUMS](docs/SHA256SUMS)).

In the commands below:
- `[laptop]` = a terminal on the laptop, `[pi]` = `ssh pi@192.168.1.11`, `[docker]` = a terminal inside the ROS 2 container on the Pi.
- The car's IP is `192.168.1.11`. Change it if yours is different.
- On the Pi, `~/temp` is the same folder as `/root/temp` inside docker.

---

## Part A: run the trained network on the car

### A1. Get the code (laptop, once)
```bash
[laptop] git clone https://github.com/SpringTea44/R2-imitation-obstacle-avoidance.git
[laptop] cd R2-imitation-obstacle-avoidance
[laptop] ssh-copy-id pi@192.168.1.11          # SSH without a password (once)
```

### A2. Copy the files to the car (laptop, once and after every code change)
```bash
[laptop] ssh pi@192.168.1.11 'mkdir -p ~/temp/training ~/temp/ekf ~/temp/maps'
[laptop] scp car/*.py car/*.npz car/*.onnx          pi@192.168.1.11:~/temp/training/
[laptop] scp car/recording/*.py car/config/fastdds_no_shm.xml laptop/make_route.py  pi@192.168.1.11:~/temp/
[laptop] scp car/config/ekf/* car/tools/turn_test.py pi@192.168.1.11:~/temp/ekf/
[laptop] scp car/config/maps/*                      pi@192.168.1.11:~/temp/maps/
```
Inside docker the node needs `numpy` and `onnxruntime` (it falls back to OpenCV dnn if onnxruntime is missing).

> The map in `car/config/maps/` is of OUR track. On a different track, build your own map first
> (e.g. with gmapping), save it as `/root/temp/maps/my_map.yaml`, and make a new route (step B5).

### A3. Start the car
1. Power on the car and wait ~1 minute for the Pi to boot.
2. Open 4 terminals. In each one, enter docker:
   ```bash
   [pi] docker ps --format '{{.Names}}'        # name of the ROS 2 container (changes after every restart)
   [pi] docker exec -it <container> bash
   ```
3. Start one command per terminal, in this order:
   ```bash
   [docker 1] ros2 launch yahboomcar_nav laser_bringup_launch.py          # chassis, IMU, gamepad (/joy), lidar
   [docker 2] bash /root/temp/ekf/start_ekf_imu.sh                        # EKF with IMU -> /odom
   [docker 2] ros2 launch nav2_bringup localization_launch.py map:=/root/temp/maps/my_map.yaml   # AMCL on the map
   [docker 3] ros2 launch astra_camera astro_pro_plus.launch.xml depth_registration:=true         # depth + color camera
   ```
4. Set the car's pose on the map: in RViz, **2D Pose Estimate** at the place where the car really stands
   (or open `http://192.168.1.11:8080` after starting `python3 /root/temp/map_live.py` and click **Set car pose**).
5. Check that everything is alive:
   ```bash
   [docker 4] ros2 topic hz /scan                             # ~10 Hz
   [docker 4] ros2 topic hz /camera/depth/image_raw           # shows a rate
   [docker 4] ros2 run tf2_ros tf2_echo map base_footprint    # prints a pose, no errors
   ```
   Camera error `Resource busy`, or only one Astra device in `lsusb`: power-cycle the car.

### A4. Drive by itself
```bash
[docker 4] cd /root/temp/training
[docker 4] python3 policy_node.py --ros-args -p route:=$PWD/route.npz -p race_laps:=1 -p v_limit:=0.2 -p use_camera:=true
```
- Wait for `... OFF - press button 10 to enable.` Put the car on the track.
- **Select (button 10) = self-driving ON / OFF.** Always hold the gamepad; about to crash → press Select.
- `-p race_laps:=1` drives 1 lap and stops at the start line. Use `-p loop:=true` instead to keep driving.
- Keep the default safety values. Do **not** lower `stop_dist` (0.30) or `stop_half` (20): the car will touch obstacles.
- Faster: raise `v_limit` step by step (0.25, then 0.3). At 0.35 m/s or more also set `-p stop_dist:=0.35`.

What the log says: see [car/README.md](car/README.md#log). Every press of OFF saves a black box
(`~/temp/training/hopden/tat_*.npz`, the last 3 s of lidar, images and commands) to analyze a crash.

---

## Part B: train your own network, from start to finish

Detailed beginner version of every step: [TRAINING_GUIDE.md](TRAINING_GUIDE.md).

### B1. Laptop setup (once)
```bash
[laptop] nvidia-smi                                          # must show the GPU
[laptop] conda create -n car python=3.10 -y && conda activate car
[laptop] pip install torch torchvision numpy matplotlib onnx onnxruntime opencv-python
[laptop] python -c "import torch; print(torch.cuda.is_available())"    # must print True
```

### B2. (Optional) start from our dataset
```bash
[laptop] cd laptop
[laptop] wget https://github.com/SpringTea44/R2-imitation-obstacle-avoidance/releases/download/v1.0/R2_dataset.tar.gz
[laptop] tar xzf R2_dataset.tar.gz
[laptop] mv R2_dataset/dataset_cam R2_dataset/dataset_cam2 .
[laptop] mkdir -p dataset_all && ln -s ../dataset_cam/ep_*.npz ../dataset_cam2/ep_*.npz dataset_all/
```
That is 54 episodes (13.8 min of driving). New recordings are added to it in B4.
Every laptop command from here on runs **inside the `laptop/` folder**.

### B3. Record driving data (car)
1. Start the car as in [A3](#a3-start-the-car) (do not start `policy_node.py`).
2. Start the recorder. Use a new folder for each session (`dataset_cam3`, `dataset_cam4`, ...):
   ```bash
   [docker] python3 /root/temp/data_recorder.py --ros-args -p use_camera:=true \
                -p out_dir:=/root/temp/dataset_cam3 -p base_frame:=base_footprint
   ```
   Wait for `Ready. ... Saving to /root/temp/dataset_cam3`.
3. Drive with the gamepad. **Select = start recording / stop + save** one episode (about 1 lap).
   **L2 = cancel** the episode being recorded (or delete the one just saved).
4. How to drive so the network learns well:
   - Slowly, about **0.2 m/s** (the speed the car later drives itself), smooth steering.
   - Move the obstacles every 1–2 episodes: middle, left, right, near corners, two in a row.
   - **Dodge on BOTH sides**, early (0.5–0.7 m before the obstacle), and hold the dodge until the **rear** has passed.
   - Use obstacles taller than ~20 cm and not black (lidar barely sees black glossy objects).
   - Also record a few clean laps without obstacles. Aim for **20–40+ episodes**.
5. Ctrl+C stops the recorder (it saves the episode in progress).

### B4. Copy, check and merge the data (laptop)
```bash
[laptop] scp -r pi@192.168.1.11:~/temp/dataset_cam3 ./dataset_cam3
[laptop] python3 check_dataset.py dataset_cam3                         # read the WARNINGS at the end
[laptop] mkdir -p dataset_all && ln -s ../dataset_cam3/ep_*.npz dataset_all/
[laptop] ls dataset_all/*.npz | wc -l                                   # number of episodes
```
Delete episodes that the check reports as missing camera data or with > 20% pose lost (both `ep_xxx.npz` and `ep_xxx.csv`).

### B5. Route loop (only when the track or map changes)
Record 1 episode without obstacles driving 1.2–1.5 laps along the middle, then:
```bash
[laptop] python3 make_route.py dataset_cam3/ep_XXXX.npz route.npz      # add --reverse for the other direction
```
Otherwise use the existing `laptop/route.npz` (same as `car/route.npz`).

### B6. Train
```bash
[laptop] PY=$(which python) bash train_car.sh dataset_all v4 diffusion
```
- `v4` = a new name for every run (nothing is overwritten). `diffusion` = network type (best so far).
- Takes 15–60 minutes and stops by itself (`Early stop at epoch N`).
- Watch it in another terminal: `tail -f runs_cam/v4_diff.log` or `python3 plot_progress.py --glob 'runs_cam/v4_*.log' --live`.
- Output: `runs_cam/v4_diff.npz`, `runs_cam/v4_diff_img.onnx`, `runs_cam/v4_diff.log`.

### B7. Check the result before touching the car
At the end of the log, section `VALIDATION RESULTS`:

| Metric | Good when |
|---|---|
| `Correct turn direction` | > 95% |
| `R2 w` | > 0.5 |
| `OBSTACLE/WALL NEAR` line | same targets, only near obstacles |

Replay the network exactly as on the car, on recorded episodes (better: new ones not used for training):
```bash
[laptop] python3 offline_check.py runs_cam/v4_diff.npz --route route.npz --data dataset_cam3 --plot
[laptop] python3 plot_training.py runs_cam/v4_diff.log --name "v4" --out results     # loss / metric figures
```
Clearly worse than the current network (e.g. < 90% turn direction) → the new data has a problem, go back to B4.

### B8. Package and copy to the car
```bash
[laptop] python3 package_results.py runs_cam/v4_diff.npz ../car/policy_DIFFUSION_v4
[laptop] scp ../car/policy_DIFFUSION_v4.npz ../car/policy_DIFFUSION_v4_img.onnx pi@192.168.1.11:~/temp/training/
[laptop] scp route.npz pi@192.168.1.11:~/temp/training/          # only if the route changed
```
Always copy **both** files and never rename them (the onnx name is stored inside the npz).

### B9. Test on the car
Start the car as in A3, then:
```bash
[docker] cd /root/temp/training
[docker] python3 policy_node.py --ros-args -p route:=$PWD/route.npz -p race_laps:=1 -p v_limit:=0.2 \
             -p use_camera:=true -p policy:=$PWD/policy_DIFFUSION_v4.npz
```
First 1–2 laps without obstacles, then add obstacles. Crash or strange behavior → press OFF (Select) and look at the black box:
```bash
[laptop] scp pi@192.168.1.11:~/temp/training/hopden/tat_*.npz ./hopden/
```
Repeat B3–B9 with more data where the car does badly (e.g. more dodges to the side where it hits).

### Summary of one full round
```
[car]    start bringup + EKF + AMCL + camera                       (A3)
[car]    data_recorder.py -> drive 0.2 m/s, dodge both sides      (B3)
[laptop] scp data -> check_dataset.py -> link into dataset_all    (B4)
[laptop] train_car.sh dataset_all vN diffusion                    (B6)
[laptop] VALIDATION RESULTS + offline_check.py                    (B7)
[laptop] package_results.py -> scp .npz + _img.onnx to the car    (B8)
[car]    policy_node.py -p policy:=.../policy_DIFFUSION_vN.npz    (B9)
```

---

## Part C: troubleshooting

| Symptom | Fix |
|---|---|
| Car does not move, log `Lidar data lost -> STOP` or `... depth image stale / missing -> STOP` | Lidar / camera not running: `ros2 topic hz /scan`, restart the camera, power-cycle if `Resource busy` |
| Log `Not localized (AMCL) -> STOP` | Start localization and set 2D Pose Estimate |
| Car drifts off the track | Wrong pose on the map: set 2D Pose Estimate again |
| Select does nothing | Check `ros2 topic echo /joy` shows button 10 changing; the gamepad receiver must be plugged in |
| Car touches obstacles | Use the default `stop_dist` / `stop_half`; make obstacles taller and not black; record more dodges |
| Car always dodges to one side | Record more dodges to the other side and retrain |
| `_img.onnx` not found | Copy both files from `package_results.py`, do not rename |
| `train_car.sh`: `No GPU found` | Reboot the laptop, check `nvidia-smi` |

All parameters and what the safety layers do: [car/README.md](car/README.md).

---

## More documentation

- [TRAINING_GUIDE.md](TRAINING_GUIDE.md): beginner's guide, every step explained.
- [car/README.md](car/README.md): running on the car, safety layers, log lines, parameters.
- [docs/DATASET.md](docs/DATASET.md): the dataset, statistics and figures.
- [docs/RUNS.md](docs/RUNS.md): training result of the network, figures.
