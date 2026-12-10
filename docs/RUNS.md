# Training result: the trained network (running on the car)

Diffusion network, inputs: lidar + goal on the route loop + depth camera + floor color + color image.

| | |
|---|---|
| Data | 54 episodes (dataset_cam + dataset_cam2), 12056 samples |
| Training | up to 400 epochs, early stop at epoch 254 (val not better for 40 epochs), best val at epoch 214 |
| Correct turn direction (val) | **97.3%** |
| Correct turn direction near obstacle (val) | **98.8%** |
| Steering R2 (val) | 0.60 (near obstacle 0.48) |

Files: `train.log` (training log), `network.npz` + `network_img.onnx` (network + image encoder, always together),
`network.pt` (PyTorch checkpoint). On the car the same network is the file `policy_DIFFUSION_lidar_depth_anh_v3.npz`.
This `train.log` was written by an older Vietnamese version of `train.py`: `DANH GIA TREN VAL` = validation results,
`Dung huong re` = correct turn direction, `Dung som o epoch` = early stop at epoch. The current `train.py` prints English; `plot_training.py` reads both.

## Figures (`python3 plot_training.py <log> --name "Trained network (diffusion)" --out results`)

**Training curve.** Loss drops fast in the first ~20 epochs, then improves slowly. The best val epoch (214) is the kept checkpoint.
![loss curves](figures_training/loss_curves.png)

**Validation results vs targets.** Turn direction is right 97–99% of the time. Steering amount near obstacles (R2 0.48) is
just under the 0.5 target: the network turns the right way but not always by the same amount as the human.
![metrics](figures_training/metrics.png)

**Human vs network over time (dataset_cam2).** The network (orange) follows the human's steering (blue) closely, including
the left dodges (positive values). These episodes were used in training, so the match looks better than on new data.
![offline check](figures_training/offline_check.png)
