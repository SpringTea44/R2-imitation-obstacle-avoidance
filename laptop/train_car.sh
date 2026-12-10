#!/bin/bash
# train_car.sh - Train a network for the R2 car (lidar + depth + floor color + image) on the GPU.
#
#   bash train_car.sh <data_dir> <name> [mlp|diffusion]
#   e.g. bash train_car.sh dataset_all v4 diffusion
#
# Output: runs_cam/<name>_<arch>.npz + _img.onnx + .log  (takes 15-60 min).
# Watch progress:  python3 plot_progress.py --glob 'runs_cam/<name>_*.log' --live
set -e
cd "$(dirname "$0")"
DATA=${1:?Missing data folder, e.g.: bash train_car.sh dataset_all v4 diffusion}
NAME=${2:?Missing name, e.g.: v4}
ARCH=${3:-diffusion}
PY=${PY:-/home/tra/anaconda3/envs/env_isaaclab/bin/python}

$PY -c "import torch,sys; ok=torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NONE'); sys.exit(0 if ok else 1)" \
  || { echo '!!! No GPU found (driver just updated? -> reboot). Stopping.'; exit 1; }

# REAL camera mounting of the car (measured) - do NOT change unless the camera is remounted
CAM="--camera --floor-color --cam-h 0.115 --cam-pitch -7.5 --fc-pitch -5.1 --image"
# Smooth steering / speed labels, forward-driving steps only, goal on the route.npz loop
B="--data $DATA --route route.npz --smooth 5 --v-smooth 10 --fwd-only --device cuda $CAM"

mkdir -p runs_cam
if [ "$ARCH" = "diffusion" ]; then
  EXTRA="--arch diffusion --epochs 400 --patience 40"
  TAG=diff
else
  EXTRA="--obs-weight 4"
  TAG=mlp
fi
echo "Training $ARCH on $DATA -> runs_cam/${NAME}_${TAG}.npz (log: runs_cam/${NAME}_${TAG}.log)"
$PY -u train.py $B $EXTRA --seed 0 --out runs_cam/${NAME}_${TAG}.npz > runs_cam/${NAME}_${TAG}.log 2>&1
echo "DONE. Evaluation results:"
grep -E -A5 "VALIDATION RESULTS|DANH GIA" runs_cam/${NAME}_${TAG}.log | sed -n 2,5p
