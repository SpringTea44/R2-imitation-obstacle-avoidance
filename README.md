# R2 imitation driving with obstacle avoidance

A Yahboom ROSMASTER R2 (Ackermann) car learns to drive a loop and avoid obstacles by **imitating a human driver**.
A Diffusion policy reads lidar, the goal on the route loop, the depth camera, floor color and the color image, and
outputs speed and steering. Rule-based safety layers run on top of the network: stop, back up, escape, and dodge small objects early.

- Car: Raspberry Pi, ROS 2 Foxy in docker, RPLidar, Astra Pro Plus depth camera.
- Laptop: PyTorch training on an NVIDIA GPU.

## Repository layout

| Folder | Runs on | What |
|---|---|---|
| [car/](car/) | Pi, `~/temp/training/` | `policy_node.py` (self-driving node + safety layers), `policy_common.py`, trained network (`policy_DIFFUSION_lidar_depth_anh_v3.npz` + `_img.onnx`), `route.npz`, `cam_detect.py` (depth obstacle viewer), `bench.py` (network timing) |
| [car/recording/](car/recording/) | Pi, `~/temp/` | `data_recorder.py` (record manual driving), `joy_r2_smooth.py` / `joy_teleop.py` (gamepad driving), `map_live.py` (live map in the browser) |
| [car/tools/](car/tools/) | Pi, `~/temp/` (`turn_test.py`: `~/temp/ekf/`) | hardware checks: steering center, wheel / distance / turn tests |
| [car/config/](car/config/) | Pi | EKF with IMU (`ekf/`), Fast-DDS without shared memory, the map (`maps/`) |
| [laptop/](laptop/) | Laptop | `train.py`, `train_car.sh` (one-command training), `check_dataset.py`, `offline_check.py`, `make_route.py`, `package_results.py`, plotting scripts |
| [docs/](docs/) | | [dataset description](docs/DATASET.md), [training result](docs/RUNS.md), figures |

Start here: **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)** (record → train → deploy, for beginners) and
**[car/README.md](car/README.md)** (how to run the trained network on the car, all parameters).

## Dataset and checkpoint

They are too big for git and are attached to the GitHub Release instead:

- `R2_dataset.tar.gz` (363 MB): 54 manual-driving episodes (lidar, depth, color image, pose, commands). See [docs/DATASET.md](docs/DATASET.md).
- `R2_training_result.tar.gz` (8.7 MB): `network.pt` checkpoint, `network.npz` + `network_img.onnx`, `train.log`, figures. See [docs/RUNS.md](docs/RUNS.md).

The network files needed to drive are already in [car/](car/), so the car runs without downloading anything.

## Quick start on the car

```bash
# laptop -> Pi
scp car/*.py car/*.npz car/*.onnx pi@192.168.1.11:~/temp/training/
# inside the ROS 2 container, after bringup, lidar, EKF, localization and camera are running:
cd /root/temp/training
python3 policy_node.py --ros-args -p route:=route.npz -p race_laps:=1 -p v_limit:=0.2 -p use_camera:=true
# press Select on the gamepad to start / stop
```

## Results

Trained network (validation): correct turn direction 97.3% (98.8% near obstacles). Details in [docs/RUNS.md](docs/RUNS.md).

![loss curves](docs/figures_training/loss_curves.png)
